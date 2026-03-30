"""Annealed Langevin Dynamics for SE(3) in JAX."""
import jax
import jax.numpy as jnp
import numpy as np
import jaxlie

from lib_nn import math_utils


class AnnLangDynSE3:
    """Annealed Langevin Dynamics for SE(3)."""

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

    @staticmethod
    def _marginal_prob_std(t: float, sigma: float = 0.5) -> float:
        return np.sqrt((sigma ** (2 * t) - 1.0) / (2.0 * np.log(sigma)))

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

    def sample(self, batch_size: int, get_traj: bool = False, key=None) -> jax.Array:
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


def get_sampler(name: str = "lang_dyn"):
    """Get sampler by name."""
    if name == "lang_dyn":
        return AnnLangDynSE3
    else:
        raise NotImplementedError(f"Sampler {name} not implemented.")
