"""Loss functions for JAX."""
import jax
import jax.numpy as jnp
import numpy as np
import jaxlie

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


def loss_meanflow_sg(H: jax.Array, model, key: jax.Array, dropout_key=None):
    """GraspMeanFlow GMF-SG losses (arXiv 2608.03295, Eqs. 2-3, 18-19).

    Path (t=0 data, t=1 prior): R_t = exp(t log(R1 R0^T)) R0, x_t = (1-t) x0 + t x1,
    so omega = log(R1 R0^T), v = x1 - x0. Pairs: t ~ U(0,1], s ~ U(0,t), m ~ U(s,t).
      boundary : u(T_t, t, t) = (omega, v)
      semigroup: Phi_{t->s}(T_t) = sg(Phi_{m->s}(Phi_{t->m}(T_t))), geodesic distance
    Returns (L_bd, L_sg).
    """
    n = H.shape[0]
    R0, x0 = H[:, :3, :3], H[:, :3, 3]
    k = jax.random.split(key, 5)
    R1 = jax.vmap(jaxlie.SO3.sample_uniform)(jax.random.split(k[0], n)).as_matrix()
    x1 = jax.random.normal(k[1], x0.shape)
    t = jax.random.uniform(k[2], (n,), minval=1e-3, maxval=1.0)
    s = t * jax.random.uniform(k[3], (n,))
    m = s + (t - s) * jax.random.uniform(k[4], (n,))

    w = math_utils.so3_log(R1 @ jnp.swapaxes(R0, 1, 2))
    v = x1 - x0
    Ht = math_utils.make_H(math_utils.so3_exp(t[:, None] * w) @ R0, x0 + t[:, None] * v)

    dk = [None] * 4 if dropout_key is None else list(jax.random.split(dropout_key, 4))
    w_b, v_b = model.velocity(Ht, t, t, dk[0])
    l_bd = jnp.mean(jnp.sum((w_b - w) ** 2 + (v_b - v) ** 2, axis=-1))

    Hd = model.flow_map(Ht, s, t, dk[1])
    Hc = jax.lax.stop_gradient(model.flow_map(model.flow_map(Ht, m, t, dk[2]), s, m, dk[3]))
    dR = math_utils.so3_log(Hd[:, :3, :3] @ jnp.swapaxes(Hc[:, :3, :3], 1, 2))
    l_sg = jnp.mean(jnp.sum(dR ** 2, -1) + jnp.sum((Hd[:, :3, 3] - Hc[:, :3, 3]) ** 2, -1))
    return l_bd, l_sg


def loss_graspmf(H: jax.Array, model, key: jax.Array, dropout_key=None):
    """GraspMF losses (arXiv 2608.26076, Eqs. 21-22, Sec. IV-E). t=0 prior, t=1 data.

    Body-frame residuals in so(3) + R^3, per-factor L1 (the paper's implemented norm).
      anchor   : u(H_t, t, t) = log(H_t^-1 X) / (1-t)  vs  log(H_t^-1 H1) / (1-t),  1-t >= 0.1
      semigroup: u(H_s, s, t) = log(H_s^-1 X) / (1-s)  vs  sg(log(H_s^-1 Phi(Phi(H_s,s,r),r,t)) / (t-s)),
                 weighted by w(r) = (1-r) / max(1-r, 0.1)
    Returns (L_cfm, L_semi).
    """
    n = H.shape[0]
    R1, p1 = H[:, :3, :3], H[:, :3, 3]
    k = jax.random.split(key, 6)
    R0 = jax.vmap(jaxlie.SO3.sample_uniform)(jax.random.split(k[0], n)).as_matrix()
    p0 = jax.random.normal(k[1], p1.shape)
    wpath = math_utils.so3_log(jnp.swapaxes(R0, 1, 2) @ R1)
    T = lambda m: jnp.swapaxes(m, 1, 2)

    def geo(a):
        return math_utils.make_H(R0 @ math_utils.so3_exp(a[:, None] * wpath), p0 + a[:, None] * (p1 - p0))

    def l1(Ha, Ra, pa, Rb, pb):
        """per-sample |log(Ha^-1 A) - log(Ha^-1 B)|_1 for each factor."""
        R, p = Ha[:, :3, :3], Ha[:, :3, 3]
        dw = math_utils.so3_log(T(R) @ Ra) - math_utils.so3_log(T(R) @ Rb)
        return jnp.abs(dw).sum(-1), jnp.abs((pa - p) - (pb - p)).sum(-1)

    dk = [None] * 4 if dropout_key is None else list(jax.random.split(dropout_key, 4))
    lo = 1e-2

    # anchor: t ~ 0.98 Beta(1.9, 1) + 0.02 U, rescaled to [1e-2, 1]
    mix = jnp.where(jax.random.bernoulli(k[2], 0.98, (n,)),
                    jax.random.beta(k[3], 1.9, 1.0, (n,)), jax.random.uniform(k[3], (n,)))
    t = lo + (1 - lo) * mix
    Ht = geo(t)
    Rx, px = model.endpoint(Ht, t, t, dk[0])
    lw, lp = l1(Ht, Rx, px, R1, p1)
    l_cfm = jnp.mean((lw + lp) / jnp.maximum(1 - t, 0.1))

    # semigroup: chord t-s ~ Beta(1.5, 1.5) in [1e-2, 1], s uniform so it fits, r midpoint
    ks = jax.random.split(k[4], 2)
    L = lo + (1 - lo) * jax.random.beta(ks[0], 1.5, 1.5, (n,))
    s = jax.random.uniform(ks[1], (n,)) * (1 - L)
    te = s + L
    r = (s + te) / 2 * (1 - lo)
    s = s * (1 - lo)
    Hs = geo(s)
    Rx, px = model.endpoint(Hs, s, te, dk[1])
    Hc = jax.lax.stop_gradient(model.flow_map(model.flow_map(Hs, s, r, dk[2]), r, te, dk[3]))
    # compare velocities: pred = log(Hs^-1 X)/(1-s), target = log(Hs^-1 Hc)/(t-s)
    R, p = Hs[:, :3, :3], Hs[:, :3, 3]
    du = (math_utils.so3_log(T(R) @ Rx) / (1 - s)[:, None]
          - math_utils.so3_log(T(R) @ Hc[:, :3, :3]) / (te - s)[:, None])
    dv = (px - p) / (1 - s)[:, None] - (Hc[:, :3, 3] - p) / (te - s)[:, None]
    wr = (1 - r) / jnp.maximum(1 - r, 0.1)
    l_semi = jnp.mean(wr * (jnp.abs(du).sum(-1) + jnp.abs(dv).sum(-1)))
    return l_cfm, l_semi
