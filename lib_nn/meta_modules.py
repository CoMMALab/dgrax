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
        del dropout  # JAX uses different dropout semantics
        del dropout_prob
        del latent_dropout
        del use_tanh
        del xyz_in_all

        self.out_dim = out_dim
        self.latent_size = latent_size
        self.in_dim = in_dim
        self.norm_layers = norm_layers
        self.latent_in = latent_in
        self.weight_norm = weight_norm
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
                layer_norms.append(nnx.Linear(1, 1, rngs=rngs) if False else None)

        self.linear_layers = nnx.List(linear_layers)
        self._layer_norms_list = [ln for ln in layer_norms]  # store as plain list (no trainables)

    def __call__(self, input: jax.Array, timesteps: jax.Array, latent_vecs=None) -> jax.Array:
        t_emb = self.time_embed(timesteps)
        x_emb = self.x_embed(input)
        xyz = x_emb + t_emb

        if latent_vecs is not None:
            x = jnp.concatenate([latent_vecs, xyz, input], axis=-1)
        else:
            x = jnp.concatenate([xyz, input], axis=-1)
        x0 = x.copy()

        for layer in range(self.num_layers - 1):
            lin = self.linear_layers[layer]
            if layer in self.latent_in:
                x = jnp.concatenate([x, x0], axis=-1)

            x = lin(x)

            if layer < self.num_layers - 2:
                if (
                    self.norm_layers is not None
                    and layer in self.norm_layers
                    and not self.weight_norm
                    and self._layer_norms_list[layer] is not None
                ):
                    x = self._layer_norms_list[layer](x)
                x = nnx.relu(x)

        if hasattr(self, "th"):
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
        loc = jnp.array(cfg_points["loc"], dtype=jnp.float32)
        scale = jnp.array(cfg_points["scale"], dtype=jnp.float32)

        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        points = jax.random.uniform(key, (1000, 3), minval=-1, maxval=1) * scale + loc
        self.points_gripper = nnx.Param(points[: self.n_gripper_pts])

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

    def precompute_pc_feats(self, pc_surf: jax.Array):
        """Precompute point cloud features."""
        self.latent = nnx.data(self.vision_encoder(pc_surf))

    def unset_precompute(self):
        """Clear precomputed features."""
        self.latent = nnx.data(None)

    def __call__(self, H: jax.Array, k: jax.Array) -> jax.Array:
        p = self.geometry_encoder(H, self.points_gripper)
        k_ext = k[:, None].repeat(p.shape[1], axis=1)

        B = self.latent.shape[0]
        N = H.shape[0] // B
        npts = p.shape[1]
        z_ext = self.latent[:, None, None].repeat(N, axis=1).repeat(npts, axis=2)
        z_ext = z_ext.reshape(B * N, npts, -1)
        p = p.reshape(B * N, npts, 3)

        psi = self.feat_net(p, k_ext, z_ext)
        psi_flatten = psi.reshape(psi.shape[0], -1)
        e = self.energy_net(psi_flatten)
        return e

    def compute_sdf(self, pts: jax.Array) -> jax.Array:
        npts = pts.shape[1]
        z_ext = self.latent[:, None].repeat(npts, axis=1)

        k = jax.random.uniform(jax.random.PRNGKey(0), pts.shape[:-1])
        feats = self.feat_net(pts, k, z_ext)
        return feats[..., 0]

    def energy(self, x: jax.Array, k: jax.Array) -> jax.Array:
        H = math_utils.SO3_R3().exp_map(x).to_matrix()
        e = self.__call__(H, k)
        return e

    def score(self, x: jax.Array, k: jax.Array, create_graph: bool = False) -> jax.Array:
        """Compute score: grad of energy w.r.t. x."""
        del create_graph

        def energy_fn(x_):
            return self.energy(x_, k).sum()

        grad_fn = jax.grad(energy_fn)
        return -grad_fn(x)

    def train_step(
        self, data_batch: Dict[str, jax.Array]
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        pc_surf = data_batch["pc_surf"]
        H_grasps = data_batch["H_grasps"]
        B, N = H_grasps.shape[:2]
        loss = 0.0

        self.precompute_pc_feats(pc_surf=pc_surf)

        H_grasps = H_grasps.reshape(-1, 4, 4)

        loss_denoise = losses.loss_denoise(H=H_grasps, model=self, sigma=0.5, eps=1e-5)
        loss += self.loss_cfg["denoise_loss_weight"] * loss_denoise

        loss_sdf = None
        if (
            self.loss_cfg.get("sdf_loss_weight", None) is not None
            and self.loss_cfg["sdf_loss_weight"] > 0
        ):
            sdf_xyz = data_batch["sdf_xyz"]
            sdf_gt = data_batch["sdf_dist"]

            sdf_pred = self.compute_sdf(sdf_xyz)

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

    def eval_step(self, *args, **kwargs):
        return self.train_step(*args, **kwargs)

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


def get_meta_module(arch: str, *args, **kwargs) -> MetaVnnEbmSe3:
    """Factory function to get meta modules."""
    if kwargs.get("rngs", None) is None:
        kwargs["rngs"] = nnx.Rngs(0)

    if arch == "VnnEbmSe3":
        return MetaVnnEbmSe3(*args, **kwargs)
    else:
        raise ValueError(f"Unknown arch: {arch}")
