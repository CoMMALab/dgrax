"""Time and latent feature encoder for JAX."""
from typing import Optional
import flax
from flax import nnx
from lib_nn import jax_utils
import jax
import jax.numpy as jnp
import numpy as np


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


class TimeLatentFeatureEncoder(nnx.Module):
    """Time and latent feature encoder using MLP."""

    def __init__(
        self,
        latent_size: int,
        dims: list,
        in_dim: int = 3,
        enc_dim: int = 256,
        out_dim: int = 1,
        norm_layers: tuple = (),
        latent_in: tuple = (),
        weight_norm: bool = True,
        feats_layers: Optional[list] = None,
        rngs: nnx.Rngs = None,
    ):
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

        self.linear_layers = []
        self.layer_norms = []

        for layer in range(self.num_layers - 1):
            if layer + 1 in self.latent_in:
                out_dim = dims[layer + 1] - dims[0]
                if out_dim <= 0:
                    out_dim = dims[layer + 1] // 10
                    dims[layer + 1] = out_dim + dims[0]
            else:
                out_dim = dims[layer + 1]

            lin = nnx.Linear(dims[layer], out_dim, rngs=rngs)
            self.linear_layers.append(lin)

            if (
                not self.weight_norm
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                bn = nnx.LayerNorm(out_dim, rngs=rngs)
                self.layer_norms.append(bn)
            else:
                self.layer_norms.append(None)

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
                    and self.layer_norms[layer] is not None
                ):
                    x = self.layer_norms[layer](x)
                x = nnx.relu(x)

        if hasattr(self, "th"):
            x = jnp.tanh(x)

        return x
