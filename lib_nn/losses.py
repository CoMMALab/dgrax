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


def loss_denoise(
    H: jax.Array,
    model,
    key: jax.Array,
    dropout_key: jax.Array = None,
    sigma: float = 0.5,
    eps: float = 1e-5,
) -> jax.Array:
    """Denoising score-matching loss for SE(3) grasps.

    ``key`` seeds the perturbation noise (timestep ``t_rand`` and Gaussian ``z``)
    and must be fresh every step -- previously this was hardcoded to
    ``PRNGKey(0)``, which gave identical noise on every iteration. ``dropout_key``
    (or ``None`` for eval) is forwarded into the score's feature-net forward.
    """
    H_th = math_utils.SO3_R3(R=H[:, :3, :3], t=H[:, :3, -1])
    xw = H_th.log_map()

    key_t, key_z = jax.random.split(key)
    t_rand = jax.random.uniform(key_t, xw.shape[:-1], minval=eps, maxval=1.0)
    z = jax.random.normal(key_z, xw.shape)

    std = jnp.sqrt((sigma ** (2 * t_rand) - 1.0) / (2.0 * np.log(sigma)))
    pert_x = xw + z * std[..., None]

    grad_e = model.score(pert_x, t_rand, create_graph=True, dropout_key=dropout_key)

    y = z / std[..., None]
    loss = jnp.mean(jnp.abs(grad_e + y)) / 10.0
    return loss
