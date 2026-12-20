from functools import partial
"""SE(3) energy-based model architecture for grasp diffusion."""
import functools
from typing import Dict, Any, Optional, Tuple
import flax
from flax import nnx
import jax
import jaxlie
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
        self.W = jax_utils.Frozen(W)  # requires_grad=False upstream

    def __call__(self, x: jax.Array) -> jax.Array:
        x_proj = jnp.einsum("...,b->...b", x, self.W.value) * 2 * np.pi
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


class MeanFlowFeatureEncoder(nnx.Module):
    """Two-time feature net of GraspMF (port of the reference MeanFlowFeatureEncoder, Bukhari et al. 2026).

    Current time t and target time s get separate Fourier embeddings (width enc_dim_t each),
    concatenated and added to the point embedding repeated twice (so enc_dim == enc_dim_t).
    Unlike the SE3DIF net, latent_in layers take [x, x0] on top of their normal input width.
    """

    def __init__(self, latent_size: int, dims: list, in_dim: int = 3, enc_dim: int = 132,
                 enc_dim_t: int = 132, out_dim: int = 64, dropout=None, dropout_prob: float = 0.0,
                 norm_layers=(), latent_in=(), weight_norm: bool = True, activation: str = "relu",
                 use_tanh: bool = True, rngs: nnx.Rngs = None):
        assert enc_dim == enc_dim_t, "point embedding is added to [t_emb, s_emb]: enc_dim must equal enc_dim_t"
        emb = lambda: nnx.Sequential(GaussianFourierProjection(embed_dim=enc_dim_t, rngs=rngs),
                                     nnx.Linear(enc_dim_t, enc_dim_t, rngs=rngs), nnx.silu)
        self.time_embed_t, self.time_embed_s = emb(), emb()
        self.x_embed = nnx.Sequential(nnx.Linear(in_dim, enc_dim, rngs=rngs), nnx.silu)
        dims = [latent_size + 2 * enc_dim + in_dim] + list(dims) + [out_dim]
        self.num_layers = len(dims)
        self.latent_in, self.dropout, self.dropout_prob = tuple(latent_in), dropout, dropout_prob
        self.use_tanh = use_tanh
        self.acti = {"relu": nnx.relu, "silu": nnx.silu, "gelu": partial(jax.nn.gelu, approximate=False)}[activation]
        assert weight_norm or not norm_layers, "LayerNorm variant (weight_norm=False) not ported"
        layers = []
        for l in range(self.num_layers - 1):
            d_in = dims[l] + (dims[0] if l in self.latent_in else 0)
            wn = weight_norm and l in norm_layers
            layers.append(WeightNormLinear(d_in, dims[l + 1], rngs=rngs) if wn else nnx.Linear(d_in, dims[l + 1], rngs=rngs))
        self.linear_layers = nnx.List(layers)

    def __call__(self, x_in, timesteps, latent_vecs, dropout_key=None, timesteps_s=None):
        """timesteps = current time t, timesteps_s = target time (defaults to t, as for the SDF head)."""
        if timesteps_s is None:
            timesteps_s = timesteps
        keys = None if dropout_key is None else jax.random.split(dropout_key, self.num_layers + 1)
        ts = jnp.concatenate([self.time_embed_t(timesteps), self.time_embed_s(timesteps_s)], -1)
        xt = jnp.tile(self.x_embed(x_in), 2) + ts
        if keys is not None:
            latent_vecs = TimeLatentFeatureEncoder._dropout(latent_vecs, keys[0], 0.2)
        x0 = jnp.concatenate([latent_vecs, xt, x_in], -1)
        x = x0
        for l, lin in enumerate(self.linear_layers):
            if l in self.latent_in:
                x = jnp.concatenate([x, x0], -1)
            x = lin(x)
            if l < self.num_layers - 2:
                x = self.acti(x)
                if keys is not None and self.dropout is not None and l in self.dropout:
                    x = TimeLatentFeatureEncoder._dropout(x, keys[l + 1], self.dropout_prob)
        return jnp.tanh(x) if self.use_tanh else x


class MetaSE3DiffField(nnx.Module):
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

        self.feat_net = self._make_feat_net(cfg_feat_enc, latent_size, rngs)
        self._make_head(net_cfg, cfg_points, cfg_feat_enc, rngs)

    def _make_feat_net(self, cfg_feat_enc, latent_size, rngs):
        return TimeLatentFeatureEncoder(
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

    def _make_head(self, net_cfg, cfg_points, cfg_feat_enc, rngs):
        cfg_energy = net_cfg["energy_net"]
        act = {"relu": nnx.relu, "silu": nnx.silu}[cfg_energy.get("activation", "relu")]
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
                energy_layers.append(act)
            energy_layers.append(nnx.Linear(hidden_dim[-1], out_dim, rngs=rngs))
            self.energy_net = nnx.Sequential(*energy_layers)
        else:
            self.energy_net = nnx.Sequential(
                nnx.Linear(in_dim, hidden_dim, rngs=rngs),
                nnx.LayerNorm(hidden_dim, rngs=rngs),
                act,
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
        self, data_sample: Dict[str, jax.Array], num_samples: int = 10,
        key: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Sample grasps for a single sample."""
        pc_surf = data_sample["pc_surf"]
        pc_surf = pc_surf[None, ...]

        self.precompute_pc_feats(pc_surf=pc_surf)

        lang_dyn = AnnLangDynSE3(
            model=self,
            **self.samp_cfg,
        )
        H = lang_dyn.sample(batch_size=num_samples, key=key)

        self.unset_precompute()
        return H


@functools.partial(nnx.jit, static_argnums=2)
def _mf_rollout(model, H, steps):
    ts = jnp.linspace(model.T_PRIOR, model.T_DATA, steps + 1)
    for k in range(steps):
        one = jnp.ones(H.shape[0])
        H = model.rollout_step(H, ts[k] * one, ts[k + 1] * one)
    return H


def _project_so3(M, squarings: int = 10):
    """[n,3,3] -> nearest rotation in Frobenius norm with det = +1, i.e. the paper's
    SVD projection U diag(1, 1, det(U V^T)) V^T, computed solver-free: the optimum is
    the top eigenvector of Bar-Itzhack's 4x4 K(M), found by repeated squaring of
    K + |K|_F I (matmuls only: no cuSOLVER, differentiable, any backend).
    ponytail: power method; slow only when the top two eigenvalues of K nearly tie,
    i.e. M has no well-defined nearest rotation anyway."""
    m = M
    K = jnp.stack([
        jnp.stack([m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
        jnp.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
        jnp.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], -m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], m[:, 1, 2] + m[:, 2, 1]], -1),
        jnp.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], -m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1),
    ], -2)
    nrm = lambda X: X / (jnp.linalg.norm(X, axis=(-2, -1), keepdims=True) + 1e-30)
    A = nrm(K + jnp.linalg.norm(K, axis=(-2, -1), keepdims=True) * jnp.eye(4))
    for _ in range(squarings):
        A = nrm(A @ A)
    # A ~ q q^T: take its largest column as q
    col = jnp.argmax(jnp.linalg.norm(A, axis=-2), -1)
    q = jnp.take_along_axis(A, col[:, None, None], axis=-1)[..., 0]
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return jaxlie.SO3(q).as_matrix()


class MetaGraspMF(MetaSE3DiffField):
    """GraspMF (Bukhari et al., arXiv 2608.26076): Lie-group MeanFlow with an
    endpoint head, on the SE3DIF backbone (same as the paper's).

    G = SO(3) x R^3, t = 0 prior (Haar x N(0, I)), t = 1 data. The net predicts
    the clean grasp X(H, s, t) (9-D matrix -> SVD -> SO(3), plus 3-D translation).
    Flow map (Eqs. 12-13), a = (t - s) / (1 - s):
        R' = R exp(a log(R^T R1_hat)),   p' = p + a (p1_hat - p)
    Losses: CFM anchor at s = t + semigroup consistency (``losses.loss_graspmf``),
    plus the SE3DIF SDF auxiliary loss. Semigroup stop-gradient placement follows
    the text (the paper's Alg. 1 is ambiguous).
    """

    T_PRIOR, T_DATA = 0.0, 1.0

    def __init__(self, net_cfg: Dict, opt_cfg=None, samp_cfg=None, rngs: nnx.Rngs = None):
        net_cfg = {**net_cfg, "energy_net": {**net_cfg["energy_net"], "out_dim": 12}}
        super().__init__(net_cfg, opt_cfg, samp_cfg, rngs=rngs)
        # lambda_semi warm-up factor in [0, 1]; set per epoch by train.py (not a Param: not trained/saved)
        self.semi_ramp = nnx.Variable(jnp.asarray(1.0))

    def set_epoch(self, epoch: int):
        n = (self.loss_cfg or {}).get("semigroup_warmup_epochs", 0)
        self.semi_ramp.value = jnp.asarray(min(1.0, epoch / n) if n else 1.0)

    def _make_feat_net(self, c, latent_size, rngs):
        return MeanFlowFeatureEncoder(
            latent_size=latent_size, dims=c["dims"], in_dim=c.get("in_dim", 3), enc_dim=c.get("enc_dim", 132),
            enc_dim_t=c.get("enc_dim_t", 132), out_dim=c.get("out_dim", 64), dropout=c.get("dropout"),
            dropout_prob=c.get("dropout_prob", 0.2), norm_layers=tuple(c.get("norm_layers", ())),
            latent_in=tuple(c.get("latent_in", ())), weight_norm=c.get("weight_norm", True),
            activation=c.get("activation", "relu"), use_tanh=c.get("use_tanh", True), rngs=rngs)

    def endpoint(self, H, s, t, dropout_key=None):
        """Predicted clean grasp: (R1_hat [M,3,3], p1_hat [M,3])."""
        out = self._head(H, s, t, dropout_key)
        return _project_so3(out[:, :9].reshape(-1, 3, 3)), out[:, 9:]

    def _head(self, H, s, t, dropout_key=None):
        """Raw 12-D head output for state H at current time s, conditioned on (s, target t)."""
        p = self.geometry_encoder(H, self.points_gripper)
        B = self.latent.shape[0]
        N = H.shape[0] // B
        npts = p.shape[1]
        z = self.latent[:, None, None].repeat(N, axis=1).repeat(npts, axis=2).reshape(B * N, npts, -1)
        rep = lambda a: a[:, None].repeat(npts, axis=1)
        psi = self.feat_net(p, rep(s), z, dropout_key=dropout_key, timesteps_s=rep(t))
        return self.energy_net(psi.reshape(psi.shape[0], -1))

    def flow_map(self, H, s, t, dropout_key=None):
        """Phi(H, s, t): state at time s -> time t (s <= t < 1 or s < t <= 1)."""
        R1, p1 = self.endpoint(H, s, t, dropout_key)
        R, p = H[:, :3, :3], H[:, :3, 3]
        a = ((t - s) / (1.0 - s))[:, None]
        R_new = R @ math_utils.so3_exp(a * math_utils.so3_log(jnp.swapaxes(R, 1, 2) @ R1))
        return math_utils.make_H(R_new, p + a * (p1 - p))

    def rollout_step(self, H, a, b):
        """State at time a -> time b."""
        return self.flow_map(H, a, b)

    def sample_grasps(self, data_sample, num_samples: int = 10, key=None):
        """K steps from the prior (t=0) to data (t=1); K = samp_cfg['steps'] (1 = one-step)."""
        if key is None:
            key = jax.random.PRNGKey(0)
        self.precompute_pc_feats(pc_surf=data_sample["pc_surf"][None])
        H = _mf_rollout(self, math_utils.SO3_R3().sample(num_samples, key=key),
                        int(self.samp_cfg.get("steps", 1)))
        self.unset_precompute()
        return H

    def train_step(self, data_batch, key, deterministic: bool = False):
        self.precompute_pc_feats(pc_surf=data_batch["pc_surf"])
        H = data_batch["H_grasps"].reshape(-1, 4, 4)
        key, dkey, ksdf, ksdf_d = jax.random.split(key, 4)
        l_cfm, l_semi = losses.loss_graspmf(H, self, key, None if deterministic else dkey)
        lc = self.loss_cfg
        loss = lc["cfm_loss_weight"] * l_cfm + lc["semigroup_loss_weight"] * self.semi_ramp.value * l_semi
        metrics = {"loss_cfm": l_cfm, "loss_semigroup": l_semi}
        if lc.get("sdf_loss_weight", 0) and lc["sdf_loss_weight"] > 0:
            sdf_pred = self.compute_sdf(data_batch["sdf_xyz"], key=ksdf,
                                        dropout_key=None if deterministic else ksdf_d)
            sdf_gt = data_batch["sdf_dist"]
            if self.net_cfg["feat_net"].get("out_tanh", False):
                sdf_gt = jnp.clip(sdf_gt, -1.0, 1.0)
            metrics["loss_sdf"] = losses.loss_sdf(sdf_pred, sdf_gt)
            loss = loss + lc["sdf_loss_weight"] * metrics["loss_sdf"]
        self.unset_precompute()
        return loss, {"loss": loss, **metrics}


class MetaVSIGD(nnx.Module):
    """VSIGD (VAE-based) grasp-diffusion backend.

    Faithful JAX/Flax-NNX port of the original VSIGD implementation's ``MetaVSIGD``. Replaces the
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
        # upstream runs this lookup under torch.no_grad(): the score must not
        # differentiate through the feature field w.r.t. the grasp pose
        pt_feats = jax.lax.stop_gradient(
            self.pointnet.forward_with_plane_features(self.recon_plane_feat, p_sdf)
        )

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
        """SDF at data-domain ``pts`` [B, M, 3] (needs dom params + precompute).

        Deviation from upstream: upstream looks up plane features at the raw
        data-domain points, while the planes live in the SDF domain (``forward``
        transforms first). We transform here, consistent with ``forward``.
        """
        pt_feats = self.pointnet.forward_with_plane_features(
            self.recon_plane_feat, self.tform_pc_to_sdf_domain(pts)
        )
        if key is None:
            key = jax.random.PRNGKey(0)
        k = jax.random.uniform(key, pts.shape[:-1])
        feats = self.feat_net(pts, k, pt_feats, dropout_key=dropout_key)
        return feats[..., 0]

    def train_step(self, data_batch: Dict, key: jax.Array, deterministic: bool = False):
        """Port of upstream MetaVSIGD.train_step (DSM + clamped-SDF loss).

        The pretrained pointnet + VAE are frozen and run deterministically
        (running BN stats, posterior-mean latent); upstream runs them in train
        mode (batch BN stats, sampled latent).
        """
        self.set_dom_params(data_batch)
        self.precompute_pc_feats(data_batch["pc_surf"])
        H = data_batch["H_grasps"].reshape(-1, 4, 4)

        key_dn, key_sdf = jax.random.split(key)
        key_dn_noise, key_dn_drop = jax.random.split(key_dn)
        key_sdf_t, key_sdf_drop = jax.random.split(key_sdf)
        if deterministic:
            key_dn_drop = key_sdf_drop = None

        loss_denoise = losses.loss_denoise(
            H=H, model=self, key=key_dn_noise, dropout_key=key_dn_drop, sigma=0.5, eps=1e-5
        )
        sdf_pred = self.compute_sdf(data_batch["sdf_xyz"], key=key_sdf_t, dropout_key=key_sdf_drop)
        sdf_gt = jnp.clip(data_batch["sdf_dist"], -1.0, 1.0)  # feat_net output is tanh
        loss_sdf = losses.loss_sdf(sdf_pred, sdf_gt)

        loss = (self.loss_cfg["denoise_loss_weight"] * loss_denoise
                + self.loss_cfg["sdf_loss_weight"] * loss_sdf)
        self.unset_precompute()
        self.unset_dom_params()
        return loss, {"loss": loss, "loss_denoise": loss_denoise, "loss_sdf": loss_sdf}

    def eval_step(self, data_batch, key, **kwargs):
        return self.train_step(data_batch, key, deterministic=True)

    def sample_grasps(self, data_sample: Dict, num_samples: int = 10,
                      vae_key: Optional[jax.Array] = None,
                      key: Optional[jax.Array] = None) -> jax.Array:
        pc_surf = data_sample["pc_surf"][None, ...]
        self.set_dom_params(_batch_dom_params(data_sample))
        self.precompute_pc_feats(pc_surf, vae_key=vae_key)
        lang_dyn = AnnLangDynSE3(model=self, **self.samp_cfg)
        H = lang_dyn.sample(batch_size=num_samples, key=key)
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


# old arch names (pre GraspMF-paper naming) still accepted in configs
_ARCH_ALIASES = {"VnnEbmSe3": "SE3DiffField", "VSIGD": "vsigd"}


def canonical_arch(arch: str) -> str:
    return _ARCH_ALIASES.get(arch, arch)


def get_meta_module(arch: str, *args, **kwargs):
    """Factory function to get meta modules."""
    if kwargs.get("rngs", None) is None:
        kwargs["rngs"] = nnx.Rngs(0)
    arch = canonical_arch(arch)

    if arch == "SE3DiffField":
        return MetaSE3DiffField(*args, **kwargs)
    elif arch == "vsigd":
        return MetaVSIGD(*args, **kwargs)
    elif arch == "GraspMF":
        return MetaGraspMF(*args, **kwargs)
    else:
        raise ValueError(f"Unknown arch: {arch}")
