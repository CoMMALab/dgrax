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


if __name__ == "__main__":
    # self-check: the encoder is rotation-equivariant (latent vectors rotate with the input).
    from scipy.spatial.transform import Rotation
    jax.config.update("jax_default_matmul_precision", "highest")  # eager ops ignore the in-call context
    pc = jax.random.normal(jax.random.PRNGKey(0), (2, 1024, 3)) * 0.3
    R = jnp.asarray(Rotation.random(random_state=1).as_matrix(), jnp.float32)
    enc = VNNPointnet2(out_features=132, rngs=nnx.Rngs(0))
    z, zr = enc(pc).reshape(2, -1, 3), enc(pc @ R.T).reshape(2, -1, 3)
    err = float(jnp.abs(zr - z @ R.T).max() / jnp.abs(z).max())
    print(f"vn_pointnet equivariance rel. error {err:.1e}")
    assert err < 1e-4
    print("VN encoder self-check ok")
