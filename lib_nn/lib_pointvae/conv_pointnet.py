"""JAX/Flax-NNX port of VSIGD's ConvPointnet tri-plane encoder.

Faithful port of the original VSIGD ``lib_nn/lib_pointvae/conv_pointnet.py``. Produces
three 64x64 feature planes (xz, xy, yz) from a point cloud and samples per-query
features via bilinear ``grid_sample``. Data stays in PyTorch NCHW layout so the
loaded weights transfer directly. Frozen at inference (pretrained encoder).
"""
from typing import List

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from lib_nn.lib_pointvae import jax_ops as ops

PLANE_TYPES = ("xz", "xy", "yz")
_PLANE_AXES = {"xz": (0, 2), "xy": (0, 1), "yz": (1, 2)}


class Linear(nnx.Module):
    """nnx.Linear-equivalent storing a [in, out] kernel; matches torch Linear."""

    def __init__(self, in_dim, out_dim, bias=True, rngs=None):
        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        bound = 1.0 / np.sqrt(in_dim)
        self.kernel = nnx.Param(jax.random.uniform(key, (in_dim, out_dim), minval=-bound, maxval=bound))
        self.bias = nnx.Param(jnp.zeros((out_dim,))) if bias else None

    def __call__(self, x):
        y = x @ self.kernel.value
        if self.bias is not None:
            y = y + self.bias.value
        return y


class Conv2d(nnx.Module):
    """nn.Conv2d (OIHW kernel)."""

    def __init__(self, cin, cout, k, stride=1, padding=0, bias=True, rngs=None):
        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        self.stride = stride
        self.padding = padding
        self.weight = nnx.Param(jax.random.normal(key, (cout, cin, k, k)) * 0.02)
        self.bias = nnx.Param(jnp.zeros((cout,))) if bias else None

    def __call__(self, x):
        b = self.bias.value if self.bias is not None else None
        return ops.conv2d(x, self.weight.value, b, self.stride, self.padding)


class ConvTranspose2d(nnx.Module):
    """nn.ConvTranspose2d (weight stored in torch IOHW layout)."""

    def __init__(self, cin, cout, k, stride=1, padding=0, output_padding=0, bias=True, rngs=None):
        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.weight = nnx.Param(jax.random.normal(key, (cin, cout, k, k)) * 0.02)
        self.bias = nnx.Param(jnp.zeros((cout,))) if bias else None

    def __call__(self, x):
        b = self.bias.value if self.bias is not None else None
        return ops.conv_transpose2d(
            x, self.weight.value, b, self.stride, self.padding, self.output_padding
        )


class ResnetBlockFC(nnx.Module):
    def __init__(self, size_in, size_out=None, size_h=None, rngs=None):
        size_out = size_in if size_out is None else size_out
        size_h = min(size_in, size_out) if size_h is None else size_h
        self.fc_0 = Linear(size_in, size_h, rngs=rngs)
        self.fc_1 = Linear(size_h, size_out, rngs=rngs)
        self.shortcut = None if size_in == size_out else Linear(size_in, size_out, bias=False, rngs=rngs)

    def __call__(self, x):
        net = self.fc_0(nnx.relu(x))
        dx = self.fc_1(nnx.relu(net))
        x_s = self.shortcut(x) if self.shortcut is not None else x
        return x_s + dx


class DownConv(nnx.Module):
    def __init__(self, cin, cout, pooling=True, rngs=None):
        self.pooling = pooling
        self.conv1 = Conv2d(cin, cout, 3, stride=1, padding=1, rngs=rngs)
        self.conv2 = Conv2d(cout, cout, 3, stride=1, padding=1, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.conv1(x))
        x = nnx.relu(self.conv2(x))
        before_pool = x
        if self.pooling:
            x = ops.maxpool2d(x, 2, 2)
        return x, before_pool


class UpConv(nnx.Module):
    def __init__(self, cin, cout, rngs=None):
        self.upconv = ConvTranspose2d(cin, cout, 2, stride=2, rngs=rngs)
        self.conv1 = Conv2d(2 * cout, cout, 3, stride=1, padding=1, rngs=rngs)  # merge='concat'
        self.conv2 = Conv2d(cout, cout, 3, stride=1, padding=1, rngs=rngs)

    def __call__(self, from_down, from_up):
        from_up = self.upconv(from_up)
        x = jnp.concatenate([from_up, from_down], axis=1)  # concat on channels
        x = nnx.relu(self.conv1(x))
        x = nnx.relu(self.conv2(x))
        return x


class UNet(nnx.Module):
    def __init__(self, num_classes, in_channels, depth=4, start_filts=32, rngs=None):
        self.depth = depth
        down = []
        outs = None
        for i in range(depth):
            ins = in_channels if i == 0 else outs
            outs = start_filts * (2 ** i)
            pooling = i < depth - 1
            down.append(DownConv(ins, outs, pooling=pooling, rngs=rngs))
        up = []
        for i in range(depth - 1):
            ins = outs
            outs = ins // 2
            up.append(UpConv(ins, outs, rngs=rngs))
        self.down_convs = nnx.List(down)
        self.up_convs = nnx.List(up)
        self.conv_final = Conv2d(outs, num_classes, 1, stride=1, padding=0, rngs=rngs)

    def __call__(self, x):
        encoder_outs = []
        for module in self.down_convs:
            x, before_pool = module(x)
            encoder_outs.append(before_pool)
        for i, module in enumerate(self.up_convs):
            before_pool = encoder_outs[-(i + 2)]
            x = module(before_pool, x)
        return self.conv_final(x)


class ConvPointnet(nnx.Module):
    def __init__(
        self,
        c_dim=256,
        dim=3,
        hidden_dim=128,
        plane_resolution=64,
        padding=0.1,
        n_blocks=5,
        rngs=None,
    ):
        self.c_dim = c_dim
        self.reso_plane = plane_resolution
        self.padding = padding
        self.fc_pos = Linear(dim, 2 * hidden_dim, rngs=rngs)
        self.blocks = nnx.List(
            [ResnetBlockFC(2 * hidden_dim, hidden_dim, rngs=rngs) for _ in range(n_blocks)]
        )
        self.fc_c = Linear(hidden_dim, c_dim, rngs=rngs)
        self.hidden_dim = hidden_dim
        self.unet = UNet(c_dim, in_channels=c_dim, depth=4, start_filts=32, rngs=rngs)

    # ----------------------------------------------------------------- coords
    def normalize_coordinate(self, p, plane="xz"):
        a, b = _PLANE_AXES[plane]
        xy = jnp.stack([p[:, :, a], p[:, :, b]], axis=-1)
        xy_new = xy * 0.5 / (1 + self.padding + 10e-6) + 0.5
        xy_new = jnp.where(xy_new >= 1, 1 - 10e-6, xy_new)
        xy_new = jnp.where(xy_new < 0, 0.0, xy_new)
        return xy_new

    def coordinate2index(self, xy):
        x = jnp.floor(xy * self.reso_plane).astype(jnp.int32)
        x = jnp.clip(x, 0, self.reso_plane - 1)
        index = x[:, :, 0] + self.reso_plane * x[:, :, 1]  # [B, N]
        return index

    # --------------------------------------------------------------- pooling
    def pool_local(self, index, c):
        # c: [B, N, fea_dim]
        fea_dim = c.shape[2]
        M = self.reso_plane ** 2
        c_out = 0
        for key in PLANE_TYPES:
            fea = ops.scatter_max_bins(jnp.swapaxes(c, 1, 2), index[key], M)  # [B,fea,M]
            fea = ops.gather_bins(fea, index[key])  # [B, fea, N]
            c_out = c_out + fea
        return jnp.swapaxes(c_out, 1, 2)  # [B, N, fea]

    def generate_plane_features(self, p, c, plane="xz"):
        xy = self.normalize_coordinate(p, plane=plane)
        index = self.coordinate2index(xy)  # [B, N]
        c_t = jnp.swapaxes(c, 1, 2)  # [B, C, N]
        fea_plane = ops.scatter_mean_bins(c_t, index, self.reso_plane ** 2)  # [B,C,M]
        fea_plane = fea_plane.reshape(p.shape[0], self.c_dim, self.reso_plane, self.reso_plane)
        return self.unet(fea_plane)

    def sample_plane_feature(self, query, plane_feature, plane):
        xy = self.normalize_coordinate(query, plane=plane)  # [B,N,2] in [0,1]
        vgrid = 2.0 * xy - 1.0
        return ops.grid_sample_bilinear_border(plane_feature, vgrid[..., 0], vgrid[..., 1])

    # ----------------------------------------------------------------- public
    def get_point_cloud_features(self, p):
        index = {pl: self.coordinate2index(self.normalize_coordinate(p, pl)) for pl in PLANE_TYPES}
        net = self.fc_pos(p)
        net = self.blocks[0](net)
        for block in self.blocks[1:]:
            pooled = self.pool_local(index, net)
            net = jnp.concatenate([net, pooled], axis=2)
            net = block(net)
        return self.fc_c(net)

    def get_plane_features(self, p):
        c = self.get_point_cloud_features(p)
        return (
            self.generate_plane_features(p, c, "xz"),
            self.generate_plane_features(p, c, "xy"),
            self.generate_plane_features(p, c, "yz"),
        )

    def forward_with_plane_features(self, plane_features, query):
        idx = plane_features.shape[1] // 3
        fea = {
            "xz": plane_features[:, 0:idx],
            "xy": plane_features[:, idx : 2 * idx],
            "yz": plane_features[:, 2 * idx :],
        }
        plane_feat_sum = 0
        for pl in PLANE_TYPES:
            plane_feat_sum = plane_feat_sum + self.sample_plane_feature(query, fea[pl], pl)
        return jnp.swapaxes(plane_feat_sum, 2, 1)  # [B, N, C]
