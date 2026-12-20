"""VSIGD FiLM-conditioned Time+Latent feature encoder (JAX/Flax-NNX).

Faithful port of the original VSIGD ``lib_nn/feature_net.py``'s
``TimeLatentFeatureEncoder`` in the config the released checkpoints use:
``cond_fn_in='cc'`` (concatenated latent at the input) and ``cond_fn='film'``
(FiLM conditioning at the ``latent_in`` layers). Weight-normed linears + output
tanh, matching the baseline feat-net conventions but with FiLM blocks.
"""
from typing import Optional, List

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from lib_nn import jax_utils


class GaussianFourierProjection(nnx.Module):
    def __init__(self, embed_dim, scale=30.0, rngs=None):
        key = rngs.params() if rngs else jax.random.PRNGKey(0)
        self.W = jax_utils.Frozen(jax.random.normal(key, (embed_dim // 2,)) * scale)

    def __call__(self, x):
        x_proj = jnp.einsum("...,b->...b", x, self.W.value) * 2 * np.pi
        return jnp.concatenate([jnp.sin(x_proj), jnp.cos(x_proj)], axis=-1)


class WeightNormLinear(nnx.Module):
    """PyTorch ``weight_norm(nn.Linear)`` (dim=0); stores g/v like the baseline."""

    def __init__(self, in_dim, out_dim, rngs=None):
        lin = nnx.Linear(in_dim, out_dim, rngs=rngs)
        v = lin.kernel.value
        self.v = nnx.Param(v)
        self.g = nnx.Param(jnp.sqrt(jnp.sum(v ** 2, axis=0, keepdims=True)))
        self.bias = nnx.Param(lin.bias.value)

    def __call__(self, x):
        v = self.v.value
        kernel = self.g.value * v / jnp.sqrt(jnp.sum(v ** 2, axis=0, keepdims=True))
        return x @ kernel + self.bias.value


class FiLMConditioner(nnx.Module):
    """SiLU -> Linear -> split into (gamma, beta); x = gamma*x + beta."""

    def __init__(self, in_dim, out_dim, rngs=None):
        assert out_dim % 2 == 0
        self.lin = nnx.Linear(in_dim, out_dim, rngs=rngs)

    def __call__(self, x, embed):
        embed = self.lin(nnx.silu(embed))
        gamma, beta = jnp.split(embed, 2, axis=-1)
        return gamma * x + beta


class TimeLatentFeatureEncoderFiLM(nnx.Module):
    def __init__(
        self,
        dims: List[int],
        in_dim: int = 3,
        enc_dim: int = 132,
        out_dim: int = 7,
        latent_size: int = 256,
        latent_in=(2, 4, 6, 8),
        dropout_layers=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        dropout_prob: float = 0.2,
        rngs=None,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.latent_in = tuple(latent_in)
        self.dropout_layers = tuple(dropout_layers)
        self.dropout_prob = dropout_prob

        self.time_embed = nnx.Sequential(
            GaussianFourierProjection(embed_dim=enc_dim, rngs=rngs),
            nnx.Linear(enc_dim, enc_dim, rngs=rngs),
            nnx.silu,
        )
        self.x_embed = nnx.Sequential(
            nnx.Linear(in_dim, enc_dim, rngs=rngs),
            nnx.silu,
        )

        # cond_fn_in == 'cc': concatenate [latent, xt_emb, x_in]
        dims_full = [latent_size + enc_dim + in_dim] + list(dims) + [out_dim]
        self.num_layers = len(dims_full) - 1

        lins = []
        cond_fns: List[Optional[FiLMConditioner]] = []
        for layer in range(self.num_layers):
            d_in = dims_full[layer]
            d_out = dims_full[layer + 1]
            if layer in self.latent_in:  # cond_fn == 'film'
                cond_fns.append(FiLMConditioner(dims_full[0], d_in * 2, rngs=rngs))
            else:
                cond_fns.append(None)
            lins.append(WeightNormLinear(d_in, d_out, rngs=rngs))
        self.lins = nnx.List(lins)
        self.cond_fns = nnx.List(cond_fns)

    @staticmethod
    def _dropout(x, key, p):
        if p <= 0.0:
            return x
        keep = 1.0 - p
        mask = jax.random.bernoulli(key, keep, x.shape)
        return jnp.where(mask, x / keep, jnp.zeros_like(x))

    def __call__(self, x_in, timesteps, latent_vecs, dropout_key=None):
        deterministic = dropout_key is None
        if not deterministic:
            drop_keys = jax.random.split(dropout_key, self.num_layers)

        t_emb = self.time_embed(timesteps)
        x_emb = self.x_embed(x_in)
        xt_emb = x_emb + t_emb
        x = jnp.concatenate([latent_vecs, xt_emb, x_in], axis=-1)
        x0 = x

        for layer in range(self.num_layers):
            if layer in self.latent_in:
                x = self.cond_fns[layer](x, x0)
            x = self.lins[layer](x)
            if layer < self.num_layers - 1:
                x = nnx.relu(x)
                if not deterministic and layer in self.dropout_layers:
                    x = self._dropout(x, drop_keys[layer], self.dropout_prob)
        return jnp.tanh(x)
