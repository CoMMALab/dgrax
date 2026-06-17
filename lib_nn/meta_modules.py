"""SE(3) energy-based model architecture for grasp diffusion."""
from typing import Dict, Any, Optional, Tuple
import flax
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from lib_nn import jax_utils
from lib_nn import math_utils
from lib_nn import losses
from lib_nn import geometry_encoder_maps
from lib_nn.vnn_pointnet import VNNPointnet2
from lib_nn.langevin_dynamics import AnnLangDynSE3
from lib_nn.lib_pointvae.conv_pointnet import ConvPointnet
from lib_nn.lib_pointvae.autoencoder import BetaVAE
from lib_nn.nets_feature_net_vsigd import TimeLatentFeatureEncoderFiLM


class GaussianFourierProjection(nnx.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(self, embed_dim: int, scale: float = 30.0, rngs: nnx.Rngs = None):
        self.embed_dim = embed_dim
        self.scale = scale
        
        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        W = jax.random.normal(key, (embed_dim // 2,)) * scale
        self.W = nnx.Param(W)

    def __call__(self, x: jax.Array) -> jax.Array:
        x_proj = jnp.einsum("...,b->...b", x, self.W) * 2 * np.pi
        return jnp.concatenate([jnp.sin(x_proj), jnp.cos(x_proj)], axis=-1)


class WeightNormLinear(nnx.Module):
    """Linear layer with PyTorch-style weight normalization (``dim=0``).

    Faithful port of ``torch.nn.utils.weight_norm(nn.Linear(...))``. The weight
    is reparameterized as ``w = g * v / ||v||`` where the norm is taken over the
    input dimension per output unit. Stored params mirror PyTorch's
    ``weight_g`` / ``weight_v`` (here ``g`` and ``v`` in JAX kernel layout
    ``[in, out]``), so the optimizer updates ``g`` and ``v`` rather than ``w``
    (matching the source's training dynamics).
    """

    def __init__(self, in_dim: int, out_dim: int, rngs: nnx.Rngs = None):
        lin = nnx.Linear(in_dim, out_dim, rngs=rngs)
        v = lin.kernel.value  # [in, out]
        g = jnp.sqrt(jnp.sum(v ** 2, axis=0, keepdims=True))  # [1, out]
        self.v = nnx.Param(v)
        self.g = nnx.Param(g)
        self.bias = nnx.Param(lin.bias.value)

    def __call__(self, x: jax.Array) -> jax.Array:
        v = self.v.value
        v_norm = jnp.sqrt(jnp.sum(v ** 2, axis=0, keepdims=True))
        kernel = self.g.value * v / v_norm
        return x @ kernel + self.bias.value


class TimeLatentFeatureEncoder(nnx.Module):
    """Time and latent feature encoder using MLP."""

    def __init__(
        self,
        latent_size: int,
        dims: list,
        in_dim: int = 3,
        enc_dim: int = 256,
        out_dim: int = 1,
        dropout: Optional[list] = None,
        dropout_prob: float = 0.0,
        norm_layers: tuple = (),
        latent_in: tuple = (),
        weight_norm: bool = True,
        xyz_in_all: Optional[bool] = None,
        use_tanh: bool = False,
        latent_dropout: bool = False,
        feats_layers: Optional[list] = None,
        rngs: nnx.Rngs = None,
    ):
        del use_tanh  # source always applies output tanh (self.th); kept for back-compat
        del xyz_in_all  # unused in this configuration (always False)
        del latent_dropout  # unused, only for back-compat

        self.out_dim = out_dim
        self.latent_size = latent_size
        self.in_dim = in_dim
        self.norm_layers = norm_layers
        self.latent_in = latent_in
        self.weight_norm = weight_norm
        # per-layer dropout: list of layer indices that get dropout (after relu)
        self.dropout = dropout
        self.dropout_prob = dropout_prob
        self.feats_layers = (
            list(np.arange(0, len(dims) + 1)) if feats_layers is None else feats_layers
        )

        self.time_embed = nnx.Sequential(
            GaussianFourierProjection(embed_dim=enc_dim, rngs=rngs),
            nnx.Linear(enc_dim, enc_dim, rngs=rngs),
            nnx.silu,
        )

        self.x_embed = nnx.Sequential(
            nnx.Linear(in_dim, enc_dim, rngs=rngs),
            nnx.silu,
        )

        dims = [latent_size + enc_dim + in_dim] + dims + [out_dim]
        self.num_layers = len(dims)

        linear_layers = []
        layer_norms = []

        for layer in range(self.num_layers - 1):
            if layer + 1 in self.latent_in:
                out_dim = dims[layer + 1] - dims[0]
                if out_dim <= 0:
                    out_dim = dims[layer + 1] // 10
                    dims[layer + 1] = out_dim + dims[0]
            else:
                out_dim = dims[layer + 1]

            if (
                self.weight_norm
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                lin = WeightNormLinear(dims[layer], out_dim, rngs=rngs)
            else:
                lin = nnx.Linear(dims[layer], out_dim, rngs=rngs)
            linear_layers.append(lin)

            if (
                not self.weight_norm
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                bn = nnx.LayerNorm(out_dim, rngs=rngs)
                layer_norms.append(bn)
            else:
                layer_norms.append(None)

        self.linear_layers = nnx.List(linear_layers)
        self._layer_norms_list = [ln for ln in layer_norms]  # store as plain list (no trainables)

    @staticmethod
    def _dropout(x: jax.Array, key: jax.Array, p: float) -> jax.Array:
        """Inverted dropout with an explicit key (matches F.dropout, training)."""
        if p <= 0.0:
            return x
        keep = 1.0 - p
        mask = jax.random.bernoulli(key, keep, x.shape)
        return jnp.where(mask, x / keep, jnp.zeros_like(x))

    def __call__(
        self,
        input: jax.Array,
        timesteps: jax.Array,
        latent_vecs=None,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        # dropout is active only when a key is threaded in (training); a None key
        # means eval/inference (deterministic), mirroring the source's
        # `training=self.training` flag on every F.dropout call.
        deterministic = dropout_key is None
        if not deterministic:
            drop_keys = jax.random.split(dropout_key, self.num_layers + 1)

        t_emb = self.time_embed(timesteps)
        x_emb = self.x_embed(input)
        xyz = x_emb + t_emb

        if latent_vecs is not None:
            if not deterministic:
                # source applies a fixed p=0.2 dropout to the latent vector
                latent_vecs = self._dropout(latent_vecs, drop_keys[0], 0.2)
            x = jnp.concatenate([latent_vecs, xyz, input], axis=-1)
        else:
            x = jnp.concatenate([xyz, input], axis=-1)
        x0 = x

        for layer in range(self.num_layers - 1):
            lin = self.linear_layers[layer]
            if layer in self.latent_in:
                x = jnp.concatenate([x, x0], axis=-1)

            x = lin(x)

            if layer < self.num_layers - 2:
                ln = self._layer_norms_list[layer]
                if (
                    self.norm_layers is not None
                    and layer in self.norm_layers
                    and not self.weight_norm
                    and ln is not None
                ):
                    x = ln(x)
                x = nnx.relu(x)
                if (
                    not deterministic
                    and self.dropout is not None
                    and layer in self.dropout
                ):
                    x = self._dropout(x, drop_keys[layer + 1], self.dropout_prob)

        # source always applies a final tanh (self.th) to the features
        x = jnp.tanh(x)

        return x


class MetaVnnEbmSe3(nnx.Module):
    """SE(3) Energy-Based Model for grasp diffusion."""

    def __init__(
        self,
        net_cfg: Dict,
        opt_cfg: Optional[Dict] = None,
        samp_cfg: Optional[Dict] = None,
        rngs: nnx.Rngs = None,
    ):
        self.net_cfg = net_cfg
        self.opt_cfg = opt_cfg
        self.samp_cfg = samp_cfg
        self.loss_cfg = None

        if opt_cfg is not None:
            self.loss_cfg = opt_cfg["loss"]

        self.device = "cpu"
        self.latent = nnx.data(None)

        self.vision_encoder = VNNPointnet2(
            out_features=net_cfg["vision_encoder"]["latent_size"],
            rngs=rngs,
        )

        venc_ckpt_pretrained = net_cfg["vision_encoder"].get("pretrained_ckpt", None)
        if venc_ckpt_pretrained is not None:
            print(f"> Loaded vision encoder from {venc_ckpt_pretrained}")

        self.geometry_encoder = geometry_encoder_maps.map_projected_points

        cfg_points = net_cfg["points"]
        self.n_gripper_pts = cfg_points["n_points"]
        loc = np.array(cfg_points["loc"], dtype=np.float32)
        scale = np.array(cfg_points["scale"], dtype=np.float32)

        # Pre-sampled gripper points. Frozen (not optimized); replicates the
        # source's numpy seed=123 sampling so from-scratch JAX training uses the
        # same fixed points as the PyTorch baseline.
        rng = np.random.RandomState(123)
        points = rng.rand(1000, 3).astype(np.float32)
        points = (points - 0.5) * 2.0
        points = points[: self.n_gripper_pts, :] * scale + loc
        self.points_gripper = nnx.Param(jnp.asarray(points))

        cfg_feat_enc = net_cfg["feat_net"]
        latent_size = cfg_feat_enc["latent_size"]

        self.feat_net = TimeLatentFeatureEncoder(
            latent_size=latent_size,
            dims=cfg_feat_enc["dims"],
            in_dim=cfg_feat_enc.get("in_dim", 3),
            enc_dim=cfg_feat_enc.get("enc_dim", 132),
            out_dim=cfg_feat_enc.get("out_dim", 7),
            latent_in=cfg_feat_enc.get("latent_in", 4),
            norm_layers=cfg_feat_enc.get("norm_layers", ()),
            weight_norm=cfg_feat_enc.get("weight_norm", True),
            feats_layers=cfg_feat_enc.get("feats_layers", None),
            rngs=rngs,
        )

        cfg_energy = net_cfg["energy_net"]
        in_dim = cfg_points["n_points"] * cfg_feat_enc["out_dim"]
        if cfg_energy.get("in_dim_aux", None) is not None:
            in_dim += cfg_energy["in_dim_aux"]
        hidden_dim = cfg_energy["hidden_dim"]
        out_dim = cfg_energy.get("out_dim", 1)

        if isinstance(hidden_dim, (list, tuple)):
            energy_layers = []
            for i in range(len(hidden_dim)):
                dim_in = in_dim if i == 0 else hidden_dim[i - 1]
                dim_out = hidden_dim[i]
                energy_layers.append(nnx.Linear(dim_in, dim_out, rngs=rngs))
                energy_layers.append(nnx.LayerNorm(dim_out, rngs=rngs))
                energy_layers.append(nnx.relu)
            energy_layers.append(nnx.Linear(hidden_dim[-1], out_dim, rngs=rngs))
            self.energy_net = nnx.Sequential(*energy_layers)
        else:
            self.energy_net = nnx.Sequential(
                nnx.Linear(in_dim, hidden_dim, rngs=rngs),
                nnx.LayerNorm(hidden_dim, rngs=rngs),
                nnx.relu,
                nnx.Linear(hidden_dim, out_dim, rngs=rngs),
            )

    def get_opt_params(self):
        """Get optimizer parameters."""
        lrs = self.opt_cfg["lr_per_group"]
        return [
            {
                "params": self.feat_net.parameters(),
                "lr": lrs["feat_net"],
            },
            {
                "params": self.energy_net.parameters(),
                "lr": lrs["energy_net"],
            },
        ]

    def at_epoch_begin(self, epoch: int):
        """Update loss weights at epoch begin."""
        assert self.loss_cfg is not None
        for key in self.loss_cfg:
            if "_schedule" in key:
                params_sched = self.loss_cfg[key]
                r0, r1 = params_sched["range"]
                del_t = params_sched["epochs"]
                e0 = params_sched["epoch0"]

                key_weight = key.replace("_schedule", "_weight")
                weight = self.loss_cfg[key_weight]
                if epoch >= e0:
                    w = (r1 - r0) * (epoch - e0) / del_t
                    weight = min(max(w, r0), r1)
                    self.loss_cfg[key_weight] = weight
                print(f"+ {key_weight}: {weight}")

    def at_epoch_end(self, epoch: int):
        """End-of-epoch hook (no-op; mirrors source)."""
        pass

    def precompute_pc_feats(self, pc_surf: jax.Array):
        """Precompute point cloud features."""
        self.latent = nnx.data(self.vision_encoder(pc_surf))

    def unset_precompute(self):
        """Clear precomputed features."""
        self.latent = nnx.data(None)

    def __call__(
        self, H: jax.Array, k: jax.Array, dropout_key: Optional[jax.Array] = None
    ) -> jax.Array:
        p = self.geometry_encoder(H, self.points_gripper)
        k_ext = k[:, None].repeat(p.shape[1], axis=1)

        B = self.latent.shape[0]
        N = H.shape[0] // B
        npts = p.shape[1]
        z_ext = self.latent[:, None, None].repeat(N, axis=1).repeat(npts, axis=2)
        z_ext = z_ext.reshape(B * N, npts, -1)
        p = p.reshape(B * N, npts, 3)

        psi = self.feat_net(p, k_ext, z_ext, dropout_key=dropout_key)
        psi_flatten = psi.reshape(psi.shape[0], -1)
        e = self.energy_net(psi_flatten)
        return e

    def compute_sdf(
        self,
        pts: jax.Array,
        key: Optional[jax.Array] = None,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        npts = pts.shape[1]
        z_ext = self.latent[:, None].repeat(npts, axis=1)

        # random timestep per query point (matches torch.rand_like in source)
        if key is None:
            key = jax.random.PRNGKey(0)
        k = jax.random.uniform(key, pts.shape[:-1])
        feats = self.feat_net(pts, k, z_ext, dropout_key=dropout_key)
        return feats[..., 0]

    def energy(
        self, x: jax.Array, k: jax.Array, dropout_key: Optional[jax.Array] = None
    ) -> jax.Array:
        H = math_utils.SO3_R3().exp_map(x).to_matrix()
        e = self.__call__(H, k, dropout_key=dropout_key)
        return e

    def score(
        self,
        x: jax.Array,
        k: jax.Array,
        create_graph: bool = False,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Compute score: grad of energy w.r.t. x.

        ``dropout_key`` is held fixed across the inner autodiff, so the dropout
        mask is constant w.r.t. ``x`` (matching the single forward sampled in
        the source's score call). ``None`` disables dropout (eval/sampling).
        """
        del create_graph

        def energy_fn(x_):
            return self.energy(x_, k, dropout_key=dropout_key).sum()

        grad_fn = jax.grad(energy_fn)
        return -grad_fn(x)

    def train_step(
        self,
        data_batch: Dict[str, jax.Array],
        key: jax.Array,
        deterministic: bool = False,
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        pc_surf = data_batch["pc_surf"]
        H_grasps = data_batch["H_grasps"]
        B, N = H_grasps.shape[:2]
        loss = 0.0

        self.precompute_pc_feats(pc_surf=pc_surf)

        H_grasps = H_grasps.reshape(-1, 4, 4)

        # split the per-step key; dropout keys are dropped in eval (deterministic)
        key_dn, key_sdf = jax.random.split(key)
        key_dn_noise, key_dn_drop = jax.random.split(key_dn)
        key_sdf_t, key_sdf_drop = jax.random.split(key_sdf)
        if deterministic:
            key_dn_drop = None
            key_sdf_drop = None

        loss_denoise = losses.loss_denoise(
            H=H_grasps,
            model=self,
            key=key_dn_noise,
            dropout_key=key_dn_drop,
            sigma=0.5,
            eps=1e-5,
        )
        loss += self.loss_cfg["denoise_loss_weight"] * loss_denoise

        loss_sdf = None
        if (
            self.loss_cfg.get("sdf_loss_weight", None) is not None
            and self.loss_cfg["sdf_loss_weight"] > 0
        ):
            sdf_xyz = data_batch["sdf_xyz"]
            sdf_gt = data_batch["sdf_dist"]

            sdf_pred = self.compute_sdf(
                sdf_xyz, key=key_sdf_t, dropout_key=key_sdf_drop
            )

            if self.net_cfg["feat_net"].get("out_tanh", False):
                sdf_gt = jnp.clip(sdf_gt, -1.0, 1.0)

            loss_sdf = losses.loss_sdf(sdf_pred, sdf_gt)
            loss += self.loss_cfg["sdf_loss_weight"] * loss_sdf

        metrics_dict = {
            "loss": loss,
            "loss_denoise": loss_denoise,
        }
        if loss_sdf is not None:
            metrics_dict["loss_sdf"] = loss_sdf

        self.unset_precompute()
        return loss, metrics_dict

    def eval_step(self, data_batch, key, **kwargs):
        # mirrors source eval_step (model.eval(): dropout disabled)
        return self.train_step(data_batch, key, deterministic=True)

    def sample_grasps(
        self, data_sample: Dict[str, jax.Array], num_samples: int = 10
    ) -> jax.Array:
        """Sample grasps for a single sample."""
        pc_surf = data_sample["pc_surf"]
        pc_surf = pc_surf[None, ...]

        self.precompute_pc_feats(pc_surf=pc_surf)

        lang_dyn = AnnLangDynSE3(
            model=self,
            **self.samp_cfg,
        )
        H = lang_dyn.sample(batch_size=num_samples)

        self.unset_precompute()
        return H


class MetaVSIGD(nnx.Module):
    """VSIGD (VAE-based) grasp-diffusion backend.

    Faithful JAX/Flax-NNX port of ``external/vsigd``'s ``MetaVSIGD``. Replaces the
    baseline's VNN encoder with a pretrained ``ConvPointnet`` tri-plane encoder +
    ``BetaVAE`` over the plane features, and uses a FiLM-conditioned feat-net.
    Object conditioning requires per-object domain params (mesh normalization),
    set via :meth:`set_dom_params` before precompute/sampling.
    """

    def __init__(
        self,
        net_cfg: Dict,
        opt_cfg: Optional[Dict] = None,
        samp_cfg: Optional[Dict] = None,
        rngs: nnx.Rngs = None,
    ):
        self.net_cfg = net_cfg
        self.opt_cfg = opt_cfg
        self.samp_cfg = samp_cfg
        self.loss_cfg = opt_cfg["loss"] if opt_cfg is not None else None
        self.device = "cpu"

        cfg_ptvae = net_cfg["ptvae"]
        feature_dim = cfg_ptvae["latent_dim"]  # pointnet c_dim (256)
        modulation_dim = feature_dim * 3
        hidden_dims = [modulation_dim] * 5
        self.vae_model = BetaVAE(
            in_channels=feature_dim * 3,
            latent_dim=modulation_dim,
            hidden_dims=hidden_dims,
            conv_out_size=cfg_ptvae.get("conv_out_size", (2, 2)),
            rngs=rngs,
        )
        self.pointnet = ConvPointnet(
            c_dim=feature_dim,
            hidden_dim=cfg_ptvae.get("pn_hidden_dim", feature_dim),
            plane_resolution=cfg_ptvae.get("plane_resolution", 64),
            rngs=rngs,
        )

        # pre-sampled gripper points (numpy seed 123, matches source/baseline)
        cfg_points = net_cfg["points"]
        self.n_gripper_pts = cfg_points["n_points"]
        loc = np.array(cfg_points["loc"], dtype=np.float32)
        scale = np.array(cfg_points["scale"], dtype=np.float32)
        rng = np.random.RandomState(123)
        points = rng.rand(1000, 3).astype(np.float32)
        points = (points - 0.5) * 2.0
        points = points[: self.n_gripper_pts, :] * scale + loc
        self.points_gripper = nnx.Param(jnp.asarray(points))

        self.geometry_encoder = geometry_encoder_maps.map_projected_points

        cfg_feat = net_cfg["feat_net"]
        self.feat_net = TimeLatentFeatureEncoderFiLM(
            dims=cfg_feat["dims"],
            in_dim=cfg_feat.get("in_dim", 3),
            enc_dim=cfg_feat["enc_dim"],
            out_dim=cfg_feat.get("out_dim", 7),
            latent_size=cfg_feat["latent_size_point_features"],
            latent_in=cfg_feat["latent_in"],
            dropout_layers=cfg_feat.get("dropout", {}).get("layers", ()),
            dropout_prob=cfg_feat.get("dropout", {}).get("layers_prob", 0.0),
            rngs=rngs,
        )

        cfg_energy = net_cfg["energy_net"]
        in_dim = cfg_points["n_points"] * cfg_feat["out_dim"]
        hidden_dim = cfg_energy["hidden_dim"]
        self.energy_net = nnx.Sequential(
            nnx.Linear(in_dim, hidden_dim, rngs=rngs),
            nnx.LayerNorm(hidden_dim, rngs=rngs),
            nnx.relu,
            nnx.Linear(hidden_dim, 1, rngs=rngs),
        )

        # state set at inference time
        self.recon_plane_feat = nnx.data(None)
        self.dp_mean = nnx.data(None)
        self.dp_mls = nnx.data(None)
        self.dp_center = nnx.data(None)
        self.dp_scale = nnx.data(None)
        self.dp_dscale = nnx.data(None)

    # ---------------------------------------------------------- domain params
    def set_dom_params(self, params: Dict):
        """Set per-object mesh-normalization params (each leading dim = batch)."""
        self.dp_mean = nnx.data(jnp.asarray(params["pc_surf_mean"]))
        self.dp_mls = nnx.data(jnp.asarray(params["mesh_load_scale"]))
        self.dp_center = nnx.data(jnp.asarray(params["norm_center"]))
        self.dp_scale = nnx.data(jnp.asarray(params["norm_scale"]))
        self.dp_dscale = nnx.data(jnp.asarray(params["data_scale"]))

    def unset_dom_params(self):
        self.dp_mean = nnx.data(None)
        self.dp_mls = nnx.data(None)
        self.dp_center = nnx.data(None)
        self.dp_scale = nnx.data(None)
        self.dp_dscale = nnx.data(None)

    def tform_pc_to_sdf_domain(self, pc: jax.Array) -> jax.Array:
        """Map workspace points [B, M, 3] back into the mesh/SDF-normalized domain."""
        mean = self.dp_mean[:, None, :]            # [B,1,3]
        mls = self.dp_mls[:, None, None]           # [B,1,1]
        center = self.dp_center[:, None, :]        # [B,1,3]
        scale = self.dp_scale[:, None, None]       # [B,1,1]
        dscale = self.dp_dscale[:, None, None]     # [B,1,1]
        pc = (pc + mean) / dscale
        pc = pc * (scale / mls) - scale * center
        return pc

    # ------------------------------------------------------------- precompute
    def precompute_pc_feats(self, pc_surf: jax.Array, vae_key: Optional[jax.Array] = None):
        """Encode object: pointnet plane features -> VAE recon plane features.

        ``vae_key=None`` uses the VAE posterior mean (deterministic, reproducible);
        pass a key to sample the latent like the stochastic source.
        """
        pc_sdf = self.tform_pc_to_sdf_domain(pc_surf)
        planes = self.pointnet.get_plane_features(pc_sdf)
        ori_feat = jnp.concatenate(planes, axis=1)
        recon = self.vae_model(ori_feat, key=vae_key)[0]
        self.recon_plane_feat = nnx.data(recon)

    def unset_precompute(self):
        self.recon_plane_feat = nnx.data(None)

    # --------------------------------------------------------------- forward
    def __call__(self, H: jax.Array, k: jax.Array, dropout_key: Optional[jax.Array] = None) -> jax.Array:
        p = self.geometry_encoder(H, self.points_gripper)  # [B*N, npts, 3]
        k_ext = k[:, None].repeat(p.shape[1], axis=1)

        B = self.recon_plane_feat.shape[0]
        N = H.shape[0] // B
        npts = p.shape[1]
        p_bn = p.reshape(B, N * npts, 3)
        p_sdf = self.tform_pc_to_sdf_domain(p_bn)
        pt_feats = self.pointnet.forward_with_plane_features(self.recon_plane_feat, p_sdf)

        z_ext = pt_feats.reshape(B * N, npts, -1)
        p3 = p_bn.reshape(B * N, npts, 3)
        psi = self.feat_net(p3, k_ext, z_ext, dropout_key=dropout_key)
        e = self.energy_net(psi.reshape(psi.shape[0], -1))
        return e

    def energy(self, x: jax.Array, k: jax.Array, dropout_key: Optional[jax.Array] = None) -> jax.Array:
        H = math_utils.SO3_R3().exp_map(x).to_matrix()
        return self.__call__(H, k, dropout_key=dropout_key)

    def score(self, x: jax.Array, k: jax.Array, create_graph: bool = False,
              dropout_key: Optional[jax.Array] = None) -> jax.Array:
        del create_graph

        def energy_fn(x_):
            return self.energy(x_, k, dropout_key=dropout_key).sum()

        return -jax.grad(energy_fn)(x)

    def compute_sdf(self, pts: jax.Array, key: Optional[jax.Array] = None,
                    dropout_key: Optional[jax.Array] = None) -> jax.Array:
        pt_feats = self.pointnet.forward_with_plane_features(self.recon_plane_feat, pts)
        if key is None:
            key = jax.random.PRNGKey(0)
        k = jax.random.uniform(key, pts.shape[:-1])
        feats = self.feat_net(pts, k, pt_feats, dropout_key=dropout_key)
        return feats[..., 0]

    def sample_grasps(self, data_sample: Dict, num_samples: int = 10,
                      vae_key: Optional[jax.Array] = None) -> jax.Array:
        pc_surf = data_sample["pc_surf"][None, ...]
        self.set_dom_params(_batch_dom_params(data_sample))
        self.precompute_pc_feats(pc_surf, vae_key=vae_key)
        lang_dyn = AnnLangDynSE3(model=self, **self.samp_cfg)
        H = lang_dyn.sample(batch_size=num_samples)
        self.unset_precompute()
        self.unset_dom_params()
        return H


def _batch_dom_params(sample: Dict) -> Dict:
    """Add a leading batch dim to a single sample's domain params."""
    out = {}
    for key in ("pc_surf_mean", "norm_center"):
        out[key] = jnp.asarray(sample[key])[None, ...]
    for key in ("mesh_load_scale", "norm_scale", "data_scale"):
        out[key] = jnp.asarray(sample[key]).reshape(1)
    return out


def get_meta_module(arch: str, *args, **kwargs):
    """Factory function to get meta modules."""
    if kwargs.get("rngs", None) is None:
        kwargs["rngs"] = nnx.Rngs(0)

    if arch == "VnnEbmSe3":
        return MetaVnnEbmSe3(*args, **kwargs)
    elif arch == "VSIGD":
        return MetaVSIGD(*args, **kwargs)
    else:
        raise ValueError(f"Unknown arch: {arch}")
