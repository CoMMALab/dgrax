"""GraspGenX's PTV3 object encoder (Point Transformer V3, encoder-only) in JAX.

Port of external/GraspGenX/graspgenx/models/ptv3/ptv3_vanilla.py, inference only, for
weights exported by scripts/export_graspgenx_ptv3.py. One object [N, 3] (meters, centered)
-> [512]; vmap for batches.

Static shapes: every stage is a padded array of ``caps[s]`` slots plus a validity mask.
For one object, PTV3's serialized attention is a single patch whenever a stage has
<= patch_size (1024) tokens, which always holds for N <= 1024, so attention is plain masked
full attention and the space-filling-curve orders (z / Hilbert) never matter. Pooling
groups voxels by parent cell (grid >> 1) and max-reduces, also order independent.

Exact-match details kept from the original: stage 0 runs on the raw points (several may share
a voxel; a sparse-conv neighbor resolves to the lowest-index point in that voxel), BatchNorm
eps 1e-3, LayerNorm eps 1e-5, exact GELU, 1/sqrt(head_dim) attention scale.
"""
from functools import partial

import jax
from flax import nnx
import jax.numpy as jnp
import numpy as np

GRID = 0.01
BIG = np.int32(2**31 - 1)
SHIFT = 8  # coordinate offset so grid + kernel offset stays >= 0 when packed


def load_params(path):
    """Exported npz -> nested dict of jnp arrays (torch module names)."""
    z = np.load(path)
    return {k: jnp.asarray(z[k]) for k in z.files}


def _pack(g):
    g = g + SHIFT
    return (g[..., 0] << 20) | (g[..., 1] << 10) | g[..., 2]  # 10 bits per axis


def _neighbors(grid, valid, offsets):
    """Sparse-conv neighbor map: idx [M, K] and found [M, K] (lowest index wins on ties)."""
    key = jnp.where(valid, _pack(grid), BIG)
    order = jnp.argsort(key, stable=True)
    sk = key[order]
    nk = _pack(grid[:, None, :] + offsets[None])
    pos = jnp.clip(jnp.searchsorted(sk, nk.reshape(-1), side="left"), 0, key.shape[0] - 1).reshape(nk.shape)
    found = (sk[pos] == nk) & valid[:, None]
    return order[pos], found


def _sparse_conv(x, idx, found, w, b=None):
    g = x[idx] * found[..., None]                       # [M, K, Cin]
    y = g.reshape(g.shape[0], -1) @ w.reshape(-1, w.shape[-1])
    return y if b is None else y + b


def _linear(p, name, x):
    return x @ p[name + ".weight"].T + p[name + ".bias"]


def _bn(p, name, x):
    return (x - p[name + ".running_mean"]) * jax.lax.rsqrt(p[name + ".running_var"] + 1e-3) * p[name + ".weight"] + p[name + ".bias"]


def _ln(p, name, x):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + 1e-5) * p[name + ".weight"] + p[name + ".bias"]


def _gelu(x):
    return jax.nn.gelu(x, approximate=False)


def _block(p, pre, x, nbr, valid, heads):
    idx, found = nbr
    # conditional positional encoding: sparse conv -> linear -> LN, residual
    c = _sparse_conv(x, idx, found, p[pre + "cpe_conv.weight"], p[pre + "cpe_conv.bias"])
    x = x + _ln(p, pre + "cpe_norm", _linear(p, pre + "cpe_linear", c))
    # attention over all valid tokens (single patch)
    M, C = x.shape
    qkv = _linear(p, pre + "attn.qkv", _ln(p, pre + "norm1", x)).reshape(M, 3, heads, C // heads)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]                       # [M, H, D]
    logits = jnp.einsum("mhd,nhd->hmn", q * (C // heads) ** -0.5, k)
    logits = jnp.where(valid[None, None, :], logits, -jnp.inf)
    a = jnp.einsum("hmn,nhd->mhd", jax.nn.softmax(logits, axis=-1), v).reshape(M, C)
    x = x + _linear(p, pre + "attn.proj", a)
    # MLP
    h = _gelu(_linear(p, pre + "mlp.fc1", _ln(p, pre + "norm2", x)))
    return x + _linear(p, pre + "mlp.fc2", h)


def _pool(p, pre, x, grid, valid, cap):
    """Group voxels by parent cell, max of projected features -> (x, grid, valid) with cap slots."""
    parent = grid >> 1
    key = jnp.where(valid, _pack(parent), BIG)
    uniq, inv = jnp.unique(key, size=cap, fill_value=BIG, return_inverse=True)
    inv = inv.reshape(-1)
    n = jnp.sum(uniq != BIG)
    seg = jnp.where(valid & (inv < cap), inv, cap)                  # invalid -> dropped
    y = jax.ops.segment_max(_linear(p, pre + "proj", x), seg, num_segments=cap)
    new_valid = jnp.arange(cap) < n
    y = jnp.where(new_valid[:, None], _gelu(_bn(p, pre + "norm", y)), 0.0)
    g = jnp.stack([(uniq >> 20) & 1023, (uniq >> 10) & 1023, uniq & 1023], -1) - SHIFT
    overflow = jnp.sum(jnp.unique(key, size=key.shape[0], fill_value=BIG) != BIG) > cap
    return y, jnp.where(new_valid[:, None], g, 0), new_valid, n, overflow


DEPTHS = (2, 2, 2, 6, 2)
CAPS = (1024, 1024, 640, 256, 64)
HEADS = (2, 4, 8, 16, 32)


@partial(jax.jit, static_argnames=("caps",))
def encode(p, pc, caps=CAPS):
    """pc [N, 3] meters, centered -> (embedding [512], voxels per stage [5], overflow flag).

    caps[s] = slots for stage s (caps[0] must be >= N). If a stage has more voxels than its cap,
    ``overflow`` is True and the result is wrong: raise the caps. Default CAPS cover every split
    object with margin for rotation augmentation (max voxels seen at stages 1-4 over full
    clouds and partial views: 841, 455, 117, 25). Smaller caps are faster (all-1024: ~23 ms
    per object on an A5000).
    """
    N = pc.shape[0]
    assert caps[0] >= N
    valid = jnp.arange(caps[0]) < N
    pc = jnp.zeros((caps[0], 3), pc.dtype).at[:N].set(pc)
    lo = jnp.where(valid[:, None], pc, jnp.inf).min(0)
    grid = jnp.where(valid[:, None], jnp.floor((pc - lo) / GRID), 0).astype(jnp.int32)

    off5, off3 = p["embedding.conv.offsets"].astype(jnp.int32), p["enc.enc0.block0.cpe_conv.offsets"].astype(jnp.int32)
    x = _sparse_conv(pc, *_neighbors(grid, valid, off5), p["embedding.conv.weight"])
    x = _gelu(_bn(p, "embedding.norm", x))
    counts, overflow = [jnp.sum(valid)], jnp.bool_(False)
    for s in range(5):
        if s > 0:
            x, grid, valid, n, of = _pool(p, f"enc.enc{s}.down.", x, grid, valid, caps[s])
            counts.append(n); overflow = overflow | of
        nbr = _neighbors(grid, valid, off3)
        for i in range(DEPTHS[s]):
            x = _block(p, f"enc.enc{s}.block{i}.", x, nbr, valid, HEADS[s])
    emb = jnp.sum(jnp.where(valid[:, None], x, 0.0), 0) / jnp.sum(valid)
    return emb, jnp.stack(counts), overflow



class PTV3Encoder(nnx.Module):
    """Frozen GraspGenX PTV3 as a model's vision encoder: pc [B, N, 3] -> [B, 512].

    ``input_scale`` maps the model's point frame to meters (1 / data_scale); the dataset already
    centers the cloud at its mean, which is GraspGenX's object frame. Weights are
    jax_utils.External: not trained, not checkpointed, reloaded from ``weights``. An object
    that overflows ptv3.CAPS gets a NaN embedding.
    """

    def __init__(self, weights: str, input_scale: float):
        from lib_nn.jax_utils import External

        self.input_scale = input_scale
        self.names = tuple(load_params(weights).keys())  # static; values below
        for k, v in load_params(weights).items():
            setattr(self, k.replace(".", "__"), External(v))

    def __call__(self, pc: jax.Array) -> jax.Array:
        p = {k: getattr(self, k.replace(".", "__")).value for k in self.names}
        emb, _, of = jax.vmap(lambda x: encode(p, x))(pc * self.input_scale)
        # a stage-cap overflow would give a silently wrong embedding: make it NaN instead, so the
        # loss / grasps go NaN visibly (no host callback: not every jaxlib build has GPU callbacks)
        return jnp.where(of[:, None], jnp.nan, emb)

if __name__ == "__main__":
    # parity with GraspGenX's PyTorch encoder (stable-sort reference, see scripts/export_graspgenx_ptv3.py).
    # Full-precision matmuls: GPU TF32 alone moves the output ~2e-3 (same size as torch's own
    # duplicate-voxel tie-breaking noise), which is fine for use but hides real port bugs.
    jax.config.update("jax_default_matmul_precision", "highest")
    p = load_params("runs-dir/jax_weights/graspgenx_ptv3_gen.npz")
    fx = np.load("runs-dir/fixtures/graspgenx_ptv3_fixtures.npz")
    for pc, name, ref, cref in zip(fx["pcs"], fx["names"], fx["emb"], fx["counts"]):
        e, c, of = encode(p, jnp.asarray(pc))
        err = float(np.abs(np.asarray(e) - ref).max() / np.abs(ref).max())
        print(f"{name:15s} rel.err {err:.1e} voxels {np.asarray(c).tolist()}")
        assert err < 1e-4 and not bool(of) and np.asarray(c).tolist() == cref.tolist(), name
    print("PTV3 parity ok")
