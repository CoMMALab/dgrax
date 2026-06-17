"""Annealed Langevin Dynamics for SE(3) in JAX."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import jaxlie

from flax import nnx

from lib_nn import math_utils


@functools.lru_cache(maxsize=None)
def _make_rollout(T, T_fit, k_steps, eps, alpha, noise_std, deterministic):
    """Build (and cache) a compiled Langevin rollout for a given config.

    The config is closed over (static), so only ``model``/``H0``/``key`` are
    traced. ``lru_cache`` keys on the config tuple, so all samplers sharing a
    config reuse one compiled graph (no per-call recompile in eval/test loops).
    The math mirrors the eager ``_step`` exactly.
    """
    sigma = 0.5  # marginal_prob_std default the model was trained with
    sigma_T = float(np.sqrt((sigma ** (2 * eps) - 1.0) / (2.0 * np.log(sigma))))

    def step_body(model, H, t, key, noise_off):
        phase = ((T - t) / T) + eps
        sigma_i = jnp.sqrt((sigma ** (2 * phase) - 1.0) / (2.0 * np.log(sigma)))
        ratio = sigma_i ** 2 / sigma_T ** 2
        c_lr = 0.003 if noise_off else alpha * ratio

        H1 = H
        for _ in range(k_steps):
            H0_in = math_utils.SO3_R3(R=H1[:, :3, :3], t=H1[:, :3, -1])
            phi0 = H0_in.log_map()
            phi0_in = jax.lax.stop_gradient(phi0)

            t_in = phase * jnp.ones_like(phi0_in[:, 0])
            d_phi = model.score(phi0_in, t_in, create_graph=False)

            if noise_off:
                noise = jnp.zeros_like(phi0_in)
            else:
                key, subkey = jax.random.split(key)
                noise = jax.random.normal(subkey, phi0_in.shape) * noise_std

            delta = c_lr / 2 * d_phi + jnp.sqrt(c_lr) * noise

            t_delta = delta[:, :3]
            w_Delta = jaxlie.SO3.exp(delta[:, 3:])

            R1_out = w_Delta @ H0_in.R
            t1_out = H0_in.t + t_delta
            H1 = math_utils.SO3_R3(R=R1_out, t=t1_out).to_matrix()

        return H1

    @nnx.jit
    def rollout(model, H0, key):
        ts = jnp.arange(T)

        def main_body(carry, t):
            H, key = carry
            key, step_key = jax.random.split(key)
            H = step_body(model, H, t, step_key, noise_off=deterministic)
            return (H, key), None

        (H, key), _ = jax.lax.scan(main_body, (H0, key), ts)

        if T_fit > 0:
            def fit_body(H, _):
                H = step_body(model, H, T, None, noise_off=True)
                return H, None

            H, _ = jax.lax.scan(fit_body, H, None, length=T_fit)
        return H

    return rollout


class AnnLangDynSE3:
    """Annealed Langevin Dynamics for SE(3).

    ``sample`` uses a ``lax.scan`` + ``nnx.jit`` fast path (one compiled graph
    for the whole T + T_fit rollout, ~70x faster than the eager loop). The eager
    ``_step`` path is retained for trajectory collection (``get_traj=True``) and
    as the reference; both share identical math and RNG threading. The jitted
    rollout is algorithmically identical, but bitwise trajectories differ by
    floating-point fusion (~1e-3/step, compounded by the chaotic dynamics) -- the
    grasp *distribution* is unchanged.
    """

    def __init__(
        self,
        model,
        T: int = 100,
        k_steps: int = 1,
        T_fit: int = 10,
        noise_std: float = 0.5,
        eps: float = 1e-3,
        alpha: float = 1e-3,
        deterministic: bool = False,
    ):
        self.model = model
        self.T = T
        self.T_fit = T_fit
        self.k_steps = k_steps
        self.noise_std = noise_std
        self.eps = eps
        self.alpha = alpha
        self.deterministic = deterministic

        self._rollout = _make_rollout(
            T, T_fit, k_steps, eps, alpha, noise_std, deterministic
        )

    @staticmethod
    def _marginal_prob_std(t: float, sigma: float = 0.5) -> float:
        return np.sqrt((sigma ** (2 * t) - 1.0) / (2.0 * np.log(sigma)))

    # ------------------------------------------------------------- eager path
    def _step(self, H0: jax.Array, t: int, noise_off: bool = False, key=None) -> jax.Array:
        phase = ((self.T - t) / self.T) + self.eps
        sigma_T = self._marginal_prob_std(self.eps)

        sigma_i = self._marginal_prob_std(phase)
        ratio = sigma_i**2 / sigma_T**2
        c_lr = self.alpha * ratio
        if noise_off:
            c_lr = 0.003

        H1 = H0
        for _ in range(self.k_steps):
            H0_in = math_utils.SO3_R3(R=H1[:, :3, :3], t=H1[:, :3, -1])
            phi0 = H0_in.log_map()

            phi0_in = jax.lax.stop_gradient(phi0)

            t_in = phase * jnp.ones_like(phi0_in[:, 0])
            d_phi = self.model.score(phi0_in, t_in, create_graph=False)

            if noise_off:
                noise = jnp.zeros_like(phi0_in)
            else:
                key, subkey = jax.random.split(key)
                noise = jax.random.normal(subkey, phi0_in.shape) * self.noise_std

            delta = c_lr / 2 * d_phi + np.sqrt(c_lr) * noise

            t_delta = delta[:, :3]
            w_Delta = jaxlie.SO3.exp(delta[:, 3:])

            R1_out = w_Delta @ H0_in.R
            t1_out = H0_in.t + t_delta
            H1 = math_utils.SO3_R3(R=R1_out, t=t1_out).to_matrix()

        return H1

    def _sample_eager(self, batch_size: int, get_traj: bool = False, key=None):
        if key is None:
            key = jax.random.PRNGKey(0)

        key, init_key = jax.random.split(key)
        H0 = math_utils.SO3_R3().sample(batch_size, key=init_key)

        Ht = H0
        if get_traj:
            trj_H = Ht[None, ...]

        for t in range(self.T):
            key, step_key = jax.random.split(key)
            Ht = self._step(Ht, t, noise_off=self.deterministic, key=step_key)
            if get_traj:
                trj_H = jnp.concatenate([trj_H, Ht[None, :]], axis=0)

        if get_traj:
            trj_H = Ht[None, ...]
        for _ in range(self.T_fit):
            Ht = self._step(Ht, self.T, noise_off=True, key=None)
            if get_traj:
                trj_H = jnp.concatenate([trj_H, Ht[None, :]], axis=0)

        if get_traj:
            return Ht, trj_H
        return Ht

    def sample(self, batch_size: int, get_traj: bool = False, key=None) -> jax.Array:
        if key is None:
            key = jax.random.PRNGKey(0)

        # trajectory collection stays on the eager path
        if get_traj:
            return self._sample_eager(batch_size, get_traj=True, key=key)

        # fast path: same init split + key threading as the eager rollout
        key, init_key = jax.random.split(key)
        H0 = math_utils.SO3_R3().sample(batch_size, key=init_key)
        return self._rollout(self.model, H0, key)


def get_sampler(name: str = "lang_dyn"):
    """Get sampler by name."""
    if name == "lang_dyn":
        return AnnLangDynSE3
    else:
        raise NotImplementedError(f"Sampler {name} not implemented.")
