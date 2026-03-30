"""Geometry encoder maps for SE(3) transformations."""
import jax
import jax.numpy as jnp


def map_projected_points(H: jax.Array, p: jax.Array) -> jax.Array:
    """Project gripper points under SE(3) transformations."""
    p_ext = jnp.concatenate([p, jnp.ones_like(p[..., :1])], axis=-1)
    p_alig = jnp.einsum("...md,pd->...pm", H, p_ext)[..., :-1]
    return p_alig
