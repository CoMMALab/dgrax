"""Loss functions for JAX."""
import jax
import jax.numpy as jnp
import numpy as np

from lib_nn import math_utils


def loss_sdf(sdf_pred: jax.Array, sdf_gt: jax.Array, clip_delta: float = 0.6) -> jax.Array:
    """SDF reconstruction loss (L1 with clipping)."""
    pred_clip_sdf = jnp.clip(sdf_pred, -10.0, clip_delta)
    target_clip_sdf = jnp.clip(sdf_gt, -10.0, clip_delta)
    l_rec = jnp.mean(jnp.abs(pred_clip_sdf - target_clip_sdf))
    return l_rec


def loss_denoise(H: jax.Array, model, sigma: float = 0.5, eps: float = 1e-5) -> jax.Array:
    """Denoising loss for SE(3) grasps."""
    H_th = math_utils.SO3_R3(R=H[:, :3, :3], t=H[:, :3, -1])
    xw = H_th.log_map()

    key = jax.random.PRNGKey(0)
    t_rand = jax.random.uniform(key, xw.shape[:-1], minval=eps, maxval=1.0)
    z = jax.random.normal(key, xw.shape)

    std = jnp.sqrt((sigma ** (2 * t_rand) - 1.0) / (2.0 * np.log(sigma)))
    pert_x = xw + z * std[..., None]

    grad_e = model.score(pert_x, t_rand, create_graph=True)

    y = z / std[..., None]
    loss = jnp.mean(jnp.abs(grad_e + y)) / 10.0
    return loss
