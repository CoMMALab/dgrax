"""VNN (Vector Neuron) equivariant layers for JAX."""
import flax
from flax import nnx
import jax
import jax.numpy as jnp
from typing import Optional


EPS = 1e-6


def knn(x: jax.Array, k: int) -> jax.Array:
    """Compute k-nearest neighbors."""
    inner = -2 * jnp.matmul(x.transpose(0, 2, 1), x)
    xx = jnp.sum(x**2, axis=1, keepdims=True)
    pairwise_distance = -xx - inner - xx.transpose(0, 2, 1)
    idx = jnp.argsort(pairwise_distance, axis=-1)[:, :, -k:]
    return idx


def get_graph_feature_cross(
    x: jax.Array, k: int = 20, idx: Optional[jax.Array] = None
) -> jax.Array:
    """Compute graph features with cross product."""
    batch_size = x.shape[0]
    num_points = x.shape[3]
    x = x.reshape(batch_size, -1, num_points)

    if idx is None:
        idx = knn(x, k=k)

    idx_base = jnp.arange(0, batch_size, dtype=jnp.int32).reshape(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.reshape(-1)

    _, num_dims, _ = x.shape
    num_dims = num_dims // 3

    x = x.transpose(0, 2, 1).reshape(batch_size * num_points, -1)
    feature = x[idx, :]
    feature = feature.reshape(batch_size, num_points, k, num_dims, 3)
    x = x.reshape(batch_size, num_points, 1, num_dims, 3).repeat(k, axis=2)
    cross = jnp.cross(feature, x, axis=-1)

    feature = jnp.concatenate((feature - x, x, cross), axis=3)
    feature = feature.transpose(0, 3, 4, 1, 2)

    return feature


def get_graph_feature(x: jax.Array, k: int = 20) -> jax.Array:
    """Edge features (neighbor - x, x) over a kNN graph built in feature space.

    x [B, C, 3, N] -> [B, 2C, 3, N, k]. Distances between VN features are rotation
    invariant, so the graph (and the output's equivariance) is too.
    """
    B, C, _, N = x.shape
    idx = knn(x.reshape(B, C * 3, N), k=k)                       # [B, N, k]
    xt = x.transpose(0, 3, 1, 2)                                 # [B, N, C, 3]
    nbr = jax.vmap(lambda f, i: f[i])(xt, idx)                   # [B, N, k, C, 3]
    ctr = jnp.broadcast_to(xt[:, :, None], nbr.shape)
    return jnp.concatenate([nbr - ctr, ctr], axis=3).transpose(0, 3, 4, 1, 2)


class VNLinear(nnx.Module):
    """Equivariant linear layer for vector neurons."""

    def __init__(self, in_channels: int, out_channels: int, rngs: nnx.Rngs = None):
        self.map_to_feat = nnx.Linear(in_channels, out_channels, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.swapaxes(self.map_to_feat(jnp.swapaxes(x, 1, -1)), 1, -1)


class VNLeakyReLU(nnx.Module):
    """Leaky ReLU for vector neurons."""

    def __init__(
        self, in_channels: int, share_nonlinearity: bool = False, negative_slope: float = 0.2,
        rngs: nnx.Rngs = None,
    ):
        if share_nonlinearity:
            self.map_to_dir = nnx.Linear(in_channels, 1, use_bias=False, rngs=rngs)
        else:
            self.map_to_dir = nnx.Linear(in_channels, in_channels, use_bias=False, rngs=rngs)
        self.negative_slope = negative_slope

    def __call__(self, x: jax.Array) -> jax.Array:
        d = jnp.swapaxes(self.map_to_dir(jnp.swapaxes(x, 1, -1)), 1, -1)
        dotprod = (x * d).sum(axis=2, keepdims=True)
        mask = (dotprod >= 0).astype(jnp.float32)
        d_norm_sq = (d * d).sum(axis=2, keepdims=True)
        x_out = self.negative_slope * x + (1 - self.negative_slope) * (
            mask * x + (1 - mask) * (x - (dotprod / (d_norm_sq + EPS)) * d)
        )
        return x_out


class VNLinearLeakyReLU(nnx.Module):
    """Linear + Leaky ReLU for vector neurons."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        share_nonlinearity: bool = False,
        use_batchnorm: bool = True,
        negative_slope: float = 0.2,
        rngs: nnx.Rngs = None,
    ):
        self.use_batchnorm = use_batchnorm
        self.negative_slope = negative_slope

        self.map_to_feat = nnx.Linear(
            in_channels, out_channels, use_bias=False, rngs=rngs
        )

        if use_batchnorm:
            self.batchnorm = VNBatchNorm(out_channels)

        if share_nonlinearity:
            self.map_to_dir = nnx.Linear(in_channels, 1, use_bias=False, rngs=rngs)
        else:
            self.map_to_dir = nnx.Linear(in_channels, out_channels, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        p = jnp.swapaxes(self.map_to_feat(jnp.swapaxes(x, 1, -1)), 1, -1)

        if self.use_batchnorm:
            p = self.batchnorm(p)

        d = jnp.swapaxes(self.map_to_dir(jnp.swapaxes(x, 1, -1)), 1, -1)
        dotprod = (p * d).sum(axis=2, keepdims=True)
        mask = (dotprod >= 0).astype(jnp.float32)
        d_norm_sq = (d * d).sum(axis=2, keepdims=True)
        x_out = self.negative_slope * p + (1 - self.negative_slope) * (
            mask * p + (1 - mask) * (p - (dotprod / (d_norm_sq + EPS)) * d)
        )

        return x_out


class VNBatchNorm(nnx.Module):
    """Batch normalization for vector neurons."""

    def __init__(self, num_features: int):
        self.bn = nnx.BatchNorm(num_features, use_running_average=False)

    def __call__(self, x: jax.Array) -> jax.Array:
        norm = jnp.sqrt((x * x).sum(axis=2, keepdims=True))
        norm_bn = self.bn(norm)
        x = x / norm * norm_bn
        return x


class VNStdFeature(nnx.Module):
    """Std feature layer for vector neurons."""

    def __init__(
        self,
        in_channels: int,
        normalize_frame: bool = False,
        share_nonlinearity: bool = False,
        use_batchnorm: bool = True,
        rngs: nnx.Rngs = None,
    ):
        self.normalize_frame = normalize_frame

        self.vn1 = VNLinearLeakyReLU(
            in_channels,
            in_channels // 2,
            share_nonlinearity=share_nonlinearity,
            use_batchnorm=use_batchnorm,
            rngs=rngs,
        )
        self.vn2 = VNLinearLeakyReLU(
            in_channels // 2,
            in_channels // 4,
            share_nonlinearity=share_nonlinearity,
            use_batchnorm=use_batchnorm,
            rngs=rngs,
        )
        if normalize_frame:
            self.vn_lin = nnx.Linear(in_channels // 4, 2, use_bias=False, rngs=rngs)
        else:
            self.vn_lin = nnx.Linear(in_channels // 4, 3, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> tuple:
        z0 = self.vn1(x)
        z0 = self.vn2(z0)
        z0 = self.vn_lin(z0.transpose(0, 2, 1)).transpose(0, 2, 1)

        if self.normalize_frame:
            v1 = z0[:, 0, :]
            v1_norm = jnp.sqrt((v1 * v1).sum(axis=1, keepdims=True))
            u1 = v1 / (v1_norm + EPS)
            v2 = z0[:, 1, :]
            v2 = v2 - (v2 * u1).sum(axis=1, keepdims=True) * u1
            v2_norm = jnp.sqrt((v2 * v2).sum(axis=1, keepdims=True))
            u2 = v2 / (v2_norm + EPS)

            u3 = jnp.cross(u1, u2)
            z0 = jnp.stack([u1, u2, u3], axis=1).transpose(0, 2, 1)
        else:
            z0 = z0.transpose(0, 2, 1)

        x_std = jnp.einsum("bijm,bjkm->bikm", x, z0)

        return x_std, z0


class VNResnetBlockFC(nnx.Module):
    """ResNet block for fully connected layers."""

    def __init__(
        self, size_in: int, size_out: Optional[int] = None, size_h: Optional[int] = None,
        rngs: nnx.Rngs = None,
    ):
        if size_out is None:
            size_out = size_in
        if size_h is None:
            size_h = min(size_in, size_out)

        self.size_in = size_in
        self.size_h = size_h
        self.size_out = size_out

        self.fc_0 = VNLinear(size_in, size_h, rngs=rngs)
        self.fc_1 = VNLinear(size_h, size_out, rngs=rngs)
        self.actvn_0 = VNLeakyReLU(size_in, negative_slope=0.2, share_nonlinearity=False, rngs=rngs)
        self.actvn_1 = VNLeakyReLU(size_h, negative_slope=0.2, share_nonlinearity=False, rngs=rngs)

        if size_in == size_out:
            self.shortcut = None
        else:
            self.shortcut = VNLinear(size_in, size_out, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        net = self.fc_0(self.actvn_0(x))
        dx = self.fc_1(self.actvn_1(net))

        if self.shortcut is not None:
            x_s = self.shortcut(x)
        else:
            x_s = x

        return x_s + dx
