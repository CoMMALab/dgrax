"""VNN (Vector Neuron) PointNet architecture for JAX."""
from typing import Optional
import flax
from flax import nnx
import jax
import jax.numpy as jnp

from lib_nn import vnn_equiv_layers


class VNNPointnet2(nnx.Module):
    """VNN PointNet-2 architecture."""

    def __init__(
        self,
        hidden_dim: int = 512,
        in_features: int = 3,
        out_features: int = 512,
        rngs: nnx.Rngs = None,
    ):
        super().__init__()

        if out_features % 3 != 0:
            print(
                "This might break. The module expects a feature to be a multiple of 3."
            )

        self.vnn_resnet = VNN_ResnetPointnet(
            c_dim=int(out_features / 3),
            dim=in_features,
            rngs=rngs,
        )

    def __call__(self, pc: jax.Array) -> jax.Array:
        with jax.default_matmul_precision("highest"):  # TF32 breaks equivariance (~4%)
            xyz_feats = self.vnn_resnet(pc)
        return xyz_feats.reshape(pc.shape[0], -1)


class VNN_ResnetPointnet(nnx.Module):
    """DGCNN-based VNN vision encoder with ResNet blocks."""

    def __init__(
        self,
        c_dim: int = 128,
        dim: int = 3,
        hidden_dim: int = 128,
        k: int = 20,
        meta_output: Optional[str] = None,
        rngs: nnx.Rngs = None,
    ):
        super().__init__()

        self.dim = dim
        self.c_dim = c_dim
        self.k = k
        self.meta_output = meta_output

        self.conv_pos = vnn_equiv_layers.VNLinearLeakyReLU(
            3, 128, negative_slope=0.0, share_nonlinearity=False, use_batchnorm=False, rngs=rngs
        )
        self.fc_pos = vnn_equiv_layers.VNLinear(128, 2 * hidden_dim, rngs=rngs)
        self.block_0 = vnn_equiv_layers.VNResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs)
        self.block_1 = vnn_equiv_layers.VNResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs)
        self.block_2 = vnn_equiv_layers.VNResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs)
        self.block_3 = vnn_equiv_layers.VNResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs)
        self.block_4 = vnn_equiv_layers.VNResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs)
        self.fc_c = vnn_equiv_layers.VNLinear(hidden_dim, c_dim, rngs=rngs)

        self.actvn_c = vnn_equiv_layers.VNLeakyReLU(
            hidden_dim, negative_slope=0.0, share_nonlinearity=False, rngs=rngs
        )

        if meta_output == "invariant_latent":
            self.std_feature = vnn_equiv_layers.VNStdFeature(
                c_dim, dim=dim, normalize_frame=True, use_batchnorm=False
            )
        elif meta_output == "invariant_latent_linear":
            self.std_feature = vnn_equiv_layers.VNStdFeature(
                c_dim, dim=dim, normalize_frame=True, use_batchnorm=False
            )
            self.vn_inv = vnn_equiv_layers.VNLinear(c_dim, dim)
        elif meta_output == "equivariant_latent_linear":
            self.vn_inv = vnn_equiv_layers.VNLinear(c_dim, dim)

    def __call__(self, p: jax.Array) -> jax.Array:
        p = p[:, None, :, :].transpose(0, 1, 3, 2)
        feat = vnn_equiv_layers.get_graph_feature_cross(p[:, :, :3, :], k=self.k)

        if p.shape[2] > 3:
            others = p[:, :, 3:, :, None]
            others = others.repeat(feat.shape[-1], axis=-1)
            feat = jnp.concatenate([feat, others], axis=2)

        net = self.conv_pos(feat)
        net = net.mean(axis=-1)

        net = self.fc_pos(net)

        net = self.block_0(net)
        pooled = net.mean(axis=-1, keepdims=True).repeat(net.shape[-1], axis=-1)
        net = jnp.concatenate([net, pooled], axis=1)

        net = self.block_1(net)
        pooled = net.mean(axis=-1, keepdims=True).repeat(net.shape[-1], axis=-1)
        net = jnp.concatenate([net, pooled], axis=1)

        net = self.block_2(net)
        pooled = net.mean(axis=-1, keepdims=True).repeat(net.shape[-1], axis=-1)
        net = jnp.concatenate([net, pooled], axis=1)

        net = self.block_3(net)
        pooled = net.mean(axis=-1, keepdims=True).repeat(net.shape[-1], axis=-1)
        net = jnp.concatenate([net, pooled], axis=1)

        net = self.block_4(net)

        net = net.mean(axis=-1)

        c = self.fc_c(self.actvn_c(net))

        if self.meta_output == "invariant_latent":
            c_std, z0 = self.std_feature(c)
            return c, c_std
        elif self.meta_output == "invariant_latent_linear":
            c_std, z0 = self.std_feature(c)
            c_std = self.vn_inv(c_std)
            return c, c_std
        elif self.meta_output == "equivariant_latent_linear":
            c_std = self.vn_inv(c)
            return c, c_std

        return c


class VNDGCNN(nnx.Module):
    """VN-DGCNN encoder (Deng et al. 2021, Vector Neurons): four edge-conv layers, each on
    a kNN graph rebuilt from the previous layer's features, concatenated, then pooled.

    Same interface as VNNPointnet2: pc [B, N, 3] -> equivariant latent [B, out_features]
    (out_features/3 vectors). No batchnorm, like the encoder it replaces.
    """

    def __init__(self, out_features: int = 132, k: int = 20, widths=(21, 21, 42, 85),
                 hidden: int = 341, rngs: nnx.Rngs = None):
        L = vnn_equiv_layers.VNLinearLeakyReLU
        self.k = k
        c1, c2, c3, c4 = widths
        self.conv1 = L(3, c1, use_batchnorm=False, rngs=rngs)       # (nbr - x, x, nbr x x)
        self.conv2 = L(2 * c1, c2, use_batchnorm=False, rngs=rngs)
        self.conv3 = L(2 * c2, c3, use_batchnorm=False, rngs=rngs)
        self.conv4 = L(2 * c3, c4, use_batchnorm=False, rngs=rngs)
        self.conv5 = L(c1 + c2 + c3 + c4, hidden, share_nonlinearity=True, use_batchnorm=False, rngs=rngs)
        self.actvn_c = vnn_equiv_layers.VNLeakyReLU(hidden, negative_slope=0.0, rngs=rngs)
        self.fc_c = vnn_equiv_layers.VNLinear(hidden, out_features // 3, rngs=rngs)

    def __call__(self, pc: jax.Array) -> jax.Array:
        x = pc.transpose(0, 2, 1)[:, None]                                       # [B, 1, 3, N]
        x1 = self.conv1(vnn_equiv_layers.get_graph_feature_cross(x, k=self.k)).mean(-1)
        x2 = self.conv2(vnn_equiv_layers.get_graph_feature(x1, k=self.k)).mean(-1)
        x3 = self.conv3(vnn_equiv_layers.get_graph_feature(x2, k=self.k)).mean(-1)
        x4 = self.conv4(vnn_equiv_layers.get_graph_feature(x3, k=self.k)).mean(-1)
        x = self.conv5(jnp.concatenate([x1, x2, x3, x4], axis=1)).mean(-1)      # [B, hidden, 3]
        c = self.fc_c(self.actvn_c(x[..., None]))[..., 0]                        # [B, out/3, 3]
        return c.reshape(pc.shape[0], -1)


class FullPrecision(nnx.Module):
    """Runs the wrapped encoder with full-precision float32 matmuls. GPU TF32 (the default)
    breaks VN equivariance by ~4%; the encoder runs once per object, so this costs ~1 ms."""

    def __init__(self, enc: nnx.Module):
        self.enc = enc

    def __call__(self, pc: jax.Array) -> jax.Array:
        with jax.default_matmul_precision("highest"):
            return self.enc(pc)


def make_vision_encoder(cfg: dict, rngs: nnx.Rngs):
    """cfg = net_cfg["vision_encoder"]; type "vn_pointnet" (default, SE3DIF's) or "vn_dgcnn"."""
    kind = cfg.get("type", "vn_pointnet")
    if kind == "vn_pointnet":
        return VNNPointnet2(out_features=cfg["latent_size"], rngs=rngs)
    if kind == "vn_dgcnn":
        m = cfg.get("width_mult", 1.0)  # scales all channel widths (params grow ~m^2)
        widths = tuple(int(round(c * m)) for c in (21, 21, 42, 85))
        return FullPrecision(VNDGCNN(out_features=cfg["latent_size"], k=cfg.get("k", 20),
                                     widths=widths, hidden=int(round(341 * m)), rngs=rngs))
    raise ValueError(f"unknown vision_encoder type {kind!r}")


if __name__ == "__main__":
    # self-check: both encoders are rotation-equivariant (latent vectors rotate with the input).
    # Full-precision matmuls: GPU TF32 alone gives ~4% error. VN-DGCNN's feature-space kNN
    # graph can flip near-tied neighbors under rotation, hence the looser tolerance.
    from scipy.spatial.transform import Rotation
    jax.config.update("jax_default_matmul_precision", "highest")
    pc = jax.random.normal(jax.random.PRNGKey(0), (2, 1024, 3)) * 0.3
    R = jnp.asarray(Rotation.random(random_state=1).as_matrix(), jnp.float32)
    for kind in ("vn_pointnet", "vn_dgcnn"):
        enc = make_vision_encoder({"type": kind, "latent_size": 132, "width_mult": 2.1}, nnx.Rngs(0))
        z, zr = enc(pc).reshape(2, -1, 3), enc(pc @ R.T).reshape(2, -1, 3)
        err = float(jnp.abs(zr - z @ R.T).max() / jnp.abs(z).max())
        n = sum(x.size for x in jax.tree.leaves(nnx.state(enc, nnx.Param)))
        print(f"{kind:12s} params {n / 1e6:.2f} M  equivariance rel. error {err:.1e}")
        assert err < (1e-4 if kind == "vn_pointnet" else 1e-2), kind
    print("VN encoder self-check ok")
