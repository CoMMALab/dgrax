"""Low-level NN ops for the VSIGD PointVAE port, matching PyTorch exactly.

Everything here operates in PyTorch's native NCHW data layout with OIHW kernels
so weight translation is (almost) a no-op and numerics match
``torch.nn.functional`` bit-for-bit up to floating-point fusion. Implemented on
``jax.lax`` primitives rather than ``flax.nnx`` conv layers to keep full control
over padding / ``output_padding`` / ``align_corners`` semantics.
"""
from typing import Optional

import jax
import jax.numpy as jnp
from jax import lax

_NCHW_OIHW = ("NCHW", "OIHW", "NCHW")


def conv2d(
    x: jax.Array,
    weight: jax.Array,
    bias: Optional[jax.Array],
    stride: int = 1,
    padding: int = 0,
) -> jax.Array:
    """torch.nn.functional.conv2d. ``weight`` is OIHW ([Cout, Cin, kH, kW])."""
    out = lax.conv_general_dilated(
        x,
        weight,
        window_strides=(stride, stride),
        padding=[(padding, padding), (padding, padding)],
        dimension_numbers=_NCHW_OIHW,
    )
    if bias is not None:
        out = out + bias[None, :, None, None]
    return out


def conv_transpose2d(
    x: jax.Array,
    weight_torch: jax.Array,
    bias: Optional[jax.Array],
    stride: int = 1,
    padding: int = 0,
    output_padding: int = 0,
) -> jax.Array:
    """torch.nn.ConvTranspose2d. ``weight_torch`` is PyTorch layout IOHW
    ([Cin, Cout, kH, kW]); converted here to a flipped OIHW kernel and run as a
    dilated (fractionally-strided) forward convolution -- the standard transpose
    -conv recipe. PyTorch output size = stride*(in-1) - 2*pad + (k-1) + outpad + 1.
    """
    cin, cout, kh, kw = weight_torch.shape
    w = jnp.transpose(weight_torch, (1, 0, 2, 3))  # [Cout, Cin, kH, kW]
    w = w[:, :, ::-1, ::-1]  # spatial flip
    pad_h = (kh - 1 - padding, kh - 1 - padding + output_padding)
    pad_w = (kw - 1 - padding, kw - 1 - padding + output_padding)
    out = lax.conv_general_dilated(
        x,
        w,
        window_strides=(1, 1),
        padding=[pad_h, pad_w],
        lhs_dilation=(stride, stride),
        dimension_numbers=_NCHW_OIHW,
    )
    if bias is not None:
        out = out + bias[None, :, None, None]
    return out


def batchnorm2d_eval(
    x: jax.Array,
    running_mean: jax.Array,
    running_var: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """nn.BatchNorm2d in eval mode (uses running statistics)."""
    m = running_mean[None, :, None, None]
    v = running_var[None, :, None, None]
    w = weight[None, :, None, None]
    b = bias[None, :, None, None]
    return (x - m) / jnp.sqrt(v + eps) * w + b


def leaky_relu(x: jax.Array, slope: float = 0.01) -> jax.Array:
    return jnp.where(x >= 0, x, slope * x)


def maxpool2d(x: jax.Array, k: int = 2, stride: int = 2) -> jax.Array:
    """nn.MaxPool2d over NCHW (VALID padding; even spatial sizes assumed)."""
    return lax.reduce_window(
        x,
        -jnp.inf,
        lax.max,
        window_dimensions=(1, 1, k, k),
        window_strides=(1, 1, stride, stride),
        padding="VALID",
    )


def grid_sample_bilinear_border(
    feat: jax.Array, gx: jax.Array, gy: jax.Array
) -> jax.Array:
    """F.grid_sample(mode='bilinear', padding_mode='border', align_corners=True).

    Args:
        feat: [B, C, H, W] plane features.
        gx, gy: [B, N] sample coords in [-1, 1]; gx -> width, gy -> height.
    Returns:
        [B, C, N] sampled features.
    """
    B, C, H, W = feat.shape

    ix = (gx + 1.0) * 0.5 * (W - 1)
    iy = (gy + 1.0) * 0.5 * (H - 1)
    # border mode: clamp the continuous source coordinate to the valid range
    ix = jnp.clip(ix, 0.0, W - 1.0)
    iy = jnp.clip(iy, 0.0, H - 1.0)

    x0 = jnp.floor(ix)
    y0 = jnp.floor(iy)
    x1 = x0 + 1.0
    y1 = y0 + 1.0

    wx1 = ix - x0
    wx0 = 1.0 - wx1
    wy1 = iy - y0
    wy0 = 1.0 - wy1

    x0i = jnp.clip(x0, 0, W - 1).astype(jnp.int32)
    x1i = jnp.clip(x1, 0, W - 1).astype(jnp.int32)
    y0i = jnp.clip(y0, 0, H - 1).astype(jnp.int32)
    y1i = jnp.clip(y1, 0, H - 1).astype(jnp.int32)

    def gather(fb, yi, xi):  # fb [C,H,W], yi/xi [N] -> [C,N]
        return fb[:, yi, xi]

    v00 = jax.vmap(gather)(feat, y0i, x0i)
    v01 = jax.vmap(gather)(feat, y0i, x1i)
    v10 = jax.vmap(gather)(feat, y1i, x0i)
    v11 = jax.vmap(gather)(feat, y1i, x1i)

    w00 = (wy0 * wx0)[:, None, :]
    w01 = (wy0 * wx1)[:, None, :]
    w10 = (wy1 * wx0)[:, None, :]
    w11 = (wy1 * wx1)[:, None, :]

    return v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11


def scatter_mean_bins(c: jax.Array, index: jax.Array, num_bins: int) -> jax.Array:
    """torch_scatter.scatter_mean over the last axis into ``num_bins`` bins.

    Args:
        c: [B, C, N] source values.
        index: [B, N] integer bin per point (shared across channels).
        num_bins: output bin count M.
    Returns:
        [B, C, M]; empty bins are 0 (sum 0 / clamp count to 1).
    """

    def one(cb, idxb):  # cb [C,N], idxb [N]
        C = cb.shape[0]
        sums = jnp.zeros((C, num_bins), cb.dtype).at[:, idxb].add(cb)
        counts = jnp.zeros((num_bins,), cb.dtype).at[idxb].add(1.0)
        return sums / jnp.maximum(counts, 1.0)[None, :]

    return jax.vmap(one)(c, index)


def scatter_max_bins(c: jax.Array, index: jax.Array, num_bins: int) -> jax.Array:
    """torch_scatter.scatter_max over the last axis into ``num_bins`` bins.

    Matches torch_scatter's zero-initialized output (empty bins -> 0, and the
    running max is taken against 0).
    """

    def one(cb, idxb):  # cb [C,N], idxb [N]
        C = cb.shape[0]
        # init at -inf so indexed bins get the true (possibly negative) max,
        # then fill empty bins with 0 like torch_scatter.
        out = jnp.full((C, num_bins), -jnp.inf, cb.dtype).at[:, idxb].max(cb)
        counts = jnp.zeros((num_bins,), cb.dtype).at[idxb].add(1.0)
        return jnp.where(counts[None, :] > 0, out, 0.0)

    return jax.vmap(one)(c, index)


def gather_bins(fea: jax.Array, index: jax.Array) -> jax.Array:
    """Gather pooled bin features back to points: fea[B,C,M], index[B,N]->[B,C,N]."""

    def one(fb, idxb):  # fb [C,M], idxb [N] -> [C,N]
        return fb[:, idxb]

    return jax.vmap(one)(fea, index)
