"""Metrics for grasp evaluation in JAX."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment


def empirical_emd(
    H_data,
    H_sample=None,
    n_grasps: int = 500,
    episodes: int = 1000,
) -> tuple:
    """Earth Mover's Distance (EMD) between two empirical distributions."""
    if H_sample is None:
        idx = np.random.randint(0, H_data.shape[0], n_grasps)
        H_sample = jnp.array(H_data[idx, ...], dtype=jnp.float32)
    else:
        H_sample = jnp.array(H_sample, dtype=jnp.float32)

    p_sample = H_sample[:, :3, -1]
    R_sample = H_sample[:, :3, :3]

    divergence = []
    for _ in range(episodes):
        idx = np.random.randint(0, H_data.shape[0], n_grasps)
        H_eval = jnp.array(H_data[idx, ...], dtype=jnp.float32, device=H_sample.device)

        p_eval = H_eval[:, :3, -1]
        R_eval = H_eval[:, :3, :3]

        xyz_dist = jnp.linalg.norm(p_eval[:, None, ...] - p_sample[None, ...], axis=-1)

        R12 = jnp.einsum("bmn,knd->bkmd", R_eval.transpose(0, 2, 1), R_sample)
        R12_ = R12.reshape(-1, 3, 3)

        R_dist_ = 1.0 - jnp.abs(jnp.einsum("bij,bij->b", R12_, jnp.eye(3)))
        R_dist = R_dist_.reshape(R12.shape[0], R12.shape[1])

        distance = xyz_dist + R_dist
        distance_np = np.asarray(distance)

        row_ind, col_ind = linear_sum_assignment(distance_np)
        min_distance = distance_np[row_ind, col_ind].mean()
        divergence.append(min_distance)

    mean = np.mean(divergence)
    std = np.std(divergence)
    return mean, std
