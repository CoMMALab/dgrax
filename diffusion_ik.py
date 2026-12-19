"""Diffusion-Augmented IK Solver.

Implements a Levenberg-Marquardt least-squares IK solver extended with a
diffusion-model energy score as an additional loss term.  The full objective
minimised per seed is:

    L(q) = pos_weight  * ||pos_residual(q)||²
          + ori_weight  * ||ori_residual(q)||²
          + diff_weight * E(FK_hand(q))        # EBM energy (lower = better grasp)
          + coll_weight * C(q)                 # soft collision penalty

Everything inside the optimisation loop is compiled via JAX autodiff +
lax.scan.  The fused residual is evaluated under ``jax.vmap`` (seeds and
line-search steps) and differentiated with ``jax.vjp``, so forward kinematics
and collision signed distances use pyroffi's differentiable pure-JAX paths:
the CUDA FK FFI has no batching rule (cannot be vmapped) and is bypassed by the
``custom_jvp`` fallback under autodiff anyway.  The CUDA FK kernel is instead
used for the un-vmapped, forward-only diagnostics in ``example_diffusion_ik.py``.
The diffusion energy gradient is obtained for free through JAX's XLA autodiff on
the same computation graph.

Compared with pyroffi's CUDA-accelerated solvers this is slower (pure JAX
vs. hand-written CUDA LM), but it trivially incorporates any differentiable
JAX loss term – in this case the Flax NNX energy model.

Usage
-----
    # One-time setup (after model.precompute_pc_feats has been called):
    solver = make_diffusion_ik_solver(
        robot, hand_link_index, robot_coll, model, obj_pose, obs_geoms
    )

    # In the update loop:
    cfg = solver(target_pose, rng_key, prev_cfg, obstacle_sphere_center)

Seed generation from diffusion model
-------------------------------------
`generate_diffusion_seeds` samples grasp poses from the diffusion model and
runs a quick diffusion-augmented JAX LM solve for each to obtain initial
joint-angle seeds.
These can be passed to `make_diffusion_ik_solver` via `extra_seeds`.
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Callable

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
from flax import nnx
from jax import Array

# ---------------------------------------------------------------------------
# Resolve paths so this file can be run from grasp-diffusion-jax/
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_pyroffi_SRC = os.path.join(_HERE, "..", "pyroffi", "src")
if _pyroffi_SRC not in sys.path:
    sys.path.insert(0, _pyroffi_SRC)

import pyroffi as pk
from pyroffi.collision import RobotCollision, Sphere, collide
from pyroffi.optimization_engines._ik_primitives import _LS_ALPHAS

# Importing pyroffi's IK primitives globally enables jax_enable_x64 as an import
# side effect. The diffusion-IK solver is float32 throughout (model weights, FK,
# collision, normal equations), and running it in float64 on the GPU is far
# slower to both compile and execute. Force the flag back off here, after the
# import that sets it, so the pure-JAX FK/collision paths run in single precision.
jax.config.update("jax_enable_x64", False)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_SCALE: float = 8.0   # point-cloud scale used during model training
K_NOISE_EVAL: float = 1e-3  # diffusion noise level for evaluation (≈ t→0)


# ---------------------------------------------------------------------------
# Diffusion seed generation
# ---------------------------------------------------------------------------

def generate_diffusion_seeds(
    model,
    robot: pk.Robot,
    robot_coll: RobotCollision,
    hand_link_index: int,
    obj_pose: jaxlie.SE3,
    pc_model: Array,
    static_obs_geoms: list,
    num_samples: int = 8,
    ik_seeds: int = 8,
    ik_iters: int = 30,
    obstacle_sphere_center: Array | None = None,
    obstacle_sphere_radius: float = 0.05,
    pos_weight: float = 50.0,
    ori_weight: float = 10.0,
    diffusion_weight: float = 0.25,
    collision_weight: float = 1e8,
    collision_eps: float = 0.005,
    rng_key: Array | None = None,
) -> Array:
    """Sample grasp poses from the diffusion model and solve IK for each.

    Returns a ``(num_samples, n_act)`` array of joint-angle seeds.  Each seed
    is the result of a quick diffusion-augmented LM solve (same fused
    residual as the main solver) starting from the sampled grasp pose.
    Pass the result to ``make_diffusion_ik_solver`` as ``extra_seeds`` to
    bias the search toward good grasp configurations.

    Args:
        model:            MetaSE3DiffField with precomputed PC features.
        robot:            pyroffi Robot.
        robot_coll:       Robot collision object (CUDA collision path).
        hand_link_index:  Index of the end-effector link.
        obj_pose:         SE(3) world pose of the object (translation = object centre).
        pc_model:         Point cloud in model units, shape (1024, 3).
        static_obs_geoms: Static world obstacles (list of pyroffi CollGeom).
        num_samples:      Number of diffusion grasps to sample.
        ik_seeds:         Seeds per grasp for the quick LM pre-solve.
        ik_iters:         LM iterations for the quick LM pre-solve.
        obstacle_sphere_center:
                  Dynamic sphere center used by collision term.
                  Defaults to a far-away point (effectively disabled).
        obstacle_sphere_radius:
                  Dynamic sphere radius used by collision term.
        pos_weight:       Position residual weight.
        ori_weight:       Orientation residual weight.
        diffusion_weight: Diffusion energy weight.
        collision_weight: Collision penalty weight.
        collision_eps:    Softplus margin for collision penalty (m).
        rng_key:          JAX PRNG key (default: PRNGKey(42)).

    Returns:
        Joint-angle seeds, shape (num_samples, n_act).
    """
    if rng_key is None:
        rng_key = jax.random.PRNGKey(42)
    if obstacle_sphere_center is None:
        # Keep dynamic obstacle effectively inactive during seed pre-solve.
        obstacle_sphere_center = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    else:
        obstacle_sphere_center = jnp.array(obstacle_sphere_center, dtype=jnp.float32)

    lo = jnp.array(robot.joints.lower_limits, dtype=jnp.float32)
    hi = jnp.array(robot.joints.upper_limits, dtype=jnp.float32)
    prev_cfg = (lo + hi) / 2.0

    # Sample grasps: (N, 4, 4) in model units (object-centred frame)
    H_model = np.array(
        model.sample_grasps({"pc_surf": pc_model}, num_samples=num_samples)
    )
    # Convert translation from model units to metres
    H_metres = H_model.copy()
    H_metres[:, :3, 3] /= DATA_SCALE

    # Convert from object frame to world frame
    obj_mat = np.array(obj_pose.as_matrix())  # (4, 4)
    H_world = obj_mat[None] @ H_metres  # (N, 4, 4)

    # sample_grasps may clear model latent; restore before energy-guided IK.
    model.precompute_pc_feats(jnp.array(pc_model[None]))

    quick_solve = make_diffusion_ik_solver(
        robot=robot,
        hand_link_index=hand_link_index,
        robot_coll=robot_coll,
        model=model,
        obj_pose=obj_pose,
        static_obs_geoms=static_obs_geoms,
        obstacle_sphere_radius=obstacle_sphere_radius,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
        diffusion_weight=diffusion_weight,
        collision_weight=collision_weight,
        collision_eps=collision_eps,
        num_seeds=ik_seeds,
        max_iter=ik_iters,
    )

    seeds = []
    for i, H in enumerate(H_world):
        target = jaxlie.SE3.from_matrix(jnp.array(H, dtype=jnp.float32))
        rng_key, subkey = jax.random.split(rng_key)
        cfg = quick_solve(target, subkey, prev_cfg, obstacle_sphere_center)
        seeds.append(cfg)
        prev_cfg = cfg  # warm-start next solve

    return jnp.stack(seeds, axis=0)  # (num_samples, n_act)


# ---------------------------------------------------------------------------
# Core solver factory
# ---------------------------------------------------------------------------

def make_diffusion_ik_solver(
    robot: pk.Robot,
    hand_link_index: int,
    robot_coll: RobotCollision,
    model,  # MetaSE3DiffField; precompute_pc_feats must have been called
    obj_pose: jaxlie.SE3,
    static_obs_geoms: list,
    *,
    obstacle_sphere_radius: float = 0.05,
    pos_weight: float = 50.0,
    ori_weight: float = 10.0,
    diffusion_weight: float = 0.25,
    collision_weight: float = 1e8,
    collision_eps: float = 0.005,
    num_seeds: int = 32,
    max_iter: int = 60,
    lambda_init: float = 5e-3,
    extra_seeds: Array | None = None,
    fixed_joint_mask: Array | None = None,
    line_search_points: int = 3,
    early_stop_abs_err: float = 1e-6,
    early_stop_rel_improve: float = 1e-4,
) -> Callable:
    """Build a JIT-compiled diffusion-augmented IK solver.

    The returned callable has signature::

        cfg = solve(target_pose, rng_key, previous_cfg, sphere_center)

    where ``sphere_center`` is a ``(3,)`` JAX array that can change every
    frame (it is a dynamic argument so no recompilation is needed).

    The model's latent (precomputed PC features) and all static obstacles are
    captured at creation time.  Call this function again if the object or the
    set of static obstacles changes.

    Args:
        robot:                  pyroffi Robot.
        hand_link_index:        Link index of the end-effector.
        robot_coll:             RobotCollision for the robot.
        model:                  MetaSE3DiffField with precomputed PC latent.
        obj_pose:               World-frame pose of the object centre.
        static_obs_geoms:       Fixed obstacle geometries (list of pyroffi
                                CollGeom objects, e.g. Sphere / Box).
        obstacle_sphere_radius: Radius of the single *dynamic* obstacle sphere.
        pos_weight:             Weight on position residual (Gauss-Newton).
        ori_weight:             Weight on orientation residual.
        diffusion_weight:       Weight on the diffusion energy term.
        collision_weight:       Penalty weight for world collisions.
        collision_eps:          Softplus margin for collision penalty (metres).
        num_seeds:              Total number of parallel seeds.
        max_iter:               LM iterations per seed (compiled into scan).
        lambda_init:            Initial LM damping.
        extra_seeds:            Optional extra seeds from ``generate_diffusion_seeds``,
                                shape (K, n_act).  Replaces the same number of
                                random seeds.
        fixed_joint_mask:       Boolean array (n_act,); True = do not move.

    Returns:
        solve(target_pose, rng_key, previous_cfg, sphere_center) -> Array
    """
    lower = jnp.array(robot.joints.lower_limits, dtype=jnp.float32)
    upper = jnp.array(robot.joints.upper_limits, dtype=jnp.float32)
    n_act = robot.joints.num_actuated_joints

    if fixed_joint_mask is None:
        fixed_joint_mask = jnp.zeros(n_act, dtype=jnp.bool_)

    # vmapped collision helper (batches over robot geometry dim)
    _coll_vs_world = jax.vmap(collide, in_axes=(-2, None), out_axes=-2)

    # Weight vector for the 6-DOF task residual
    W = jnp.concatenate([
        jnp.full(3, pos_weight,  dtype=jnp.float32),
        jnp.full(3, ori_weight,  dtype=jnp.float32),
    ])

    # Capture object→world inverse as a constant matrix
    _obj_tf_inv = jnp.array(obj_pose.inverse().as_matrix(), dtype=jnp.float32)

    # Extract diffusion model functional form once.
    # Keeping merge() out of traced residual code avoids materialising
    # multiple independent NNX subgraphs during JIT tracing.
    _graphdef, _model_state = nnx.split(model)
    _model = nnx.merge(_graphdef, _model_state)

    # Scalar sqrt-weights for the residual formulation
    _sqrt_dw = jnp.sqrt(jnp.array(diffusion_weight, dtype=jnp.float32))
    _sqrt_cw = jnp.sqrt(jnp.array(collision_weight,  dtype=jnp.float32))
    _obs_sphere_r = jnp.array([obstacle_sphere_radius], dtype=jnp.float32)
    _n_ls = int(max(1, min(line_search_points, len(_LS_ALPHAS))))
    _ls_alphas = jnp.array(_LS_ALPHAS[:_n_ls], dtype=jnp.float32)

    # Convert signed diffusion energy to a nonnegative penalty suitable for
    # least-squares residual stacking. Lower (more negative) energy => lower
    # penalty; high/positive energy => larger penalty.
    def _energy_penalty(energy: Array) -> Array:
        return jax.nn.softplus(energy)

    # ------------------------------------------------------------------
    # Inner primitives (closed over constants above)
    # ------------------------------------------------------------------

    def _energy_from_poses(link_poses: Array) -> Array:
        """Diffusion model energy for precomputed link poses (scalar)."""
        T_hand = jaxlie.SE3(link_poses[hand_link_index]).as_matrix()  # (4,4)
        # Transform to object-centred frame
        H_obj = _obj_tf_inv @ T_hand                        # (4,4) in metres
        # Scale translation to model training units
        H_scaled = H_obj.at[:3, 3].set(H_obj[:3, 3] * DATA_SCALE)
        H_batch = H_scaled[None]                            # (1,4,4)
        k_batch = jnp.full((1,), K_NOISE_EVAL, dtype=jnp.float32)
        return _model(H_batch, k_batch)[0, 0]               # scalar

    def _collision_from_poses(link_poses: Array, sphere_center: Array) -> Array:
        """Soft collision penalty (scalar) for precomputed link poses.

        Includes:
          - Static obstacles (closed over from ``static_obs_geoms``).
          - One dynamic sphere at ``sphere_center``.

        ``link_poses`` are the world-frame link transforms returned by the CUDA
        FK pass; the robot collision geometry is posed via ``coll.transform``
        (the same operation ``RobotCollision.at_config`` performs internally).
        """
        coll_geom = robot_coll.coll.transform(jaxlie.SE3(link_poses))
        penalty = jnp.zeros((), dtype=jnp.float32)

        for obs in static_obs_geoms:
            d = _coll_vs_world(coll_geom, obs.broadcast_to((1,)))
            penalty = penalty + jnp.sum(
                jax.nn.softplus(-d / collision_eps) * collision_eps
            )

        # Dynamic obstacle sphere — created from traced arrays so it is
        # differentiable w.r.t. sphere_center (though sphere_center is
        # not optimised, only cfg is).
        dyn_sphere = Sphere.from_center_and_radius(
            center=sphere_center,
            radius=_obs_sphere_r,
        )
        d_dyn = _coll_vs_world(coll_geom, dyn_sphere.broadcast_to((1,)))
        penalty = penalty + jnp.sum(
            jax.nn.softplus(-d_dyn / collision_eps) * collision_eps
        )
        return penalty

    def _fused_residual(
        cfg: Array,
        target_pose: jaxlie.SE3,
        sphere_center: Array,
        robot_arg: pk.Robot,
    ) -> Array:
        """Stacked residual vector for Gauss-Newton (Levenberg-Marquardt).

        Layout: [W * f_task(6) | sqrt(dw) * E(1) | sqrt(cw) * C(1)]

        A single forward-kinematics pass is computed up front and shared by the
        task, energy, and collision terms (one FK instead of relying on XLA CSE
        to fold three separate calls).

        FK uses the pure-JAX implementation here, *not* the CUDA FFI kernel: this
        residual is evaluated under ``jax.vmap`` (over seeds and over line-search
        steps) and differentiated with ``jax.vjp`` in the LM step.  The CUDA FK
        FFI has no batching rule so it cannot be vmapped, and under autodiff the
        ``custom_jvp`` on ``_fk_cuda_differentiable`` falls back to this same JAX
        FK anyway.  CUDA FK is used for the un-vmapped, forward-only diagnostics
        in ``example_diffusion_ik.py`` where it is a net win.
        """
        # Single shared JAX FK pass (vmap- and autodiff-friendly).
        link_poses = robot_arg.forward_kinematics(cfg)

        # Task residual (SE3 log-map, 6D)
        T_actual = jaxlie.SE3(link_poses[hand_link_index])
        f_task = (T_actual.inverse() @ target_pose).log()
        f_task_w = f_task * W

        # Diffusion energy as a single residual element
        e_diff = _energy_penalty(_energy_from_poses(link_poses)) * _sqrt_dw

        # Collision penalty as a single residual element
        c_coll = _collision_from_poses(link_poses, sphere_center) * _sqrt_cw

        return jnp.concatenate([f_task_w, e_diff[None], c_coll[None]])

    # ------------------------------------------------------------------
    # Single-seed Levenberg-Marquardt solve compiled with lax.scan
    # ------------------------------------------------------------------

    def _lm_solve_single(
        cfg0: Array,
        target_pose: jaxlie.SE3,
        sphere_center: Array,
        robot_arg: pk.Robot,
    ) -> tuple[Array, Array]:
        """LM refinement from one seed.

        Uses ``jax.lax.scan`` so the full ``max_iter`` iteration loop is
        compiled into a single XLA computation.  The Jacobian of the fused
        residual (task + energy + collision) is obtained via ``jax.jacrev``
        inside ``lm_step`` (no hand-written gradients).

        Steps per iteration:
          1. jacrev of fused_residual → full (N_OUT × n_act) Jacobian.
          2. Jacobi column scaling for conditioning.
          3. Normal equations with LM damping, solved via jnp.linalg.solve.
          4. Trust-region step clipping.
          5. Vectorised 5-point line search (parallel vmap over _LS_ALPHAS).
          6. Accept / reject + all-time best tracking.
        """
        lam0 = jnp.asarray(lambda_init, dtype=jnp.float32)
        abs_err_thr = jnp.asarray(early_stop_abs_err, dtype=jnp.float32)
        rel_imp_thr = jnp.asarray(early_stop_rel_improve, dtype=jnp.float32)

        # Fuse target_pose and sphere_center into residual via closure
        def _res(cfg: Array) -> Array:
            return _fused_residual(cfg, target_pose, sphere_center, robot_arg)

        init_f   = _res(cfg0)
        init_err = jnp.dot(init_f, init_f)

        def lm_step(carry, _):
            c, lam, best_c, best_err, done = carry

            def _active_step(inner_carry):
                c, lam, best_c, best_err, done = inner_carry

                # --- Jacobian + residual ---
                f_all, vjp_fn = jax.vjp(_res, c)
                J_all = jax.vmap(lambda g: vjp_fn(g)[0])(
                    jnp.eye(f_all.shape[0], dtype=f_all.dtype)
                )  # (N_OUT, n_act)
                curr_err = jnp.dot(f_all, f_all)

                # --- Jacobi column scaling ---
                col_scale = jnp.linalg.norm(J_all, axis=0) + 1e-8
                Js = J_all / col_scale[None, :]  # unit-column Jacobian

                # --- Normal equations with LM damping ---
                A   = Js.T @ Js + lam * jnp.eye(n_act, dtype=Js.dtype)
                rhs = -(Js.T @ f_all)
                p   = jnp.linalg.solve(A, rhs)  # (n_act,)

                # Unscale and freeze fixed joints
                delta = p / col_scale
                delta = jnp.where(fixed_joint_mask, 0.0, delta)

                # --- Trust-region step clipping ---
                pos_err_r = jnp.linalg.norm(f_all[:3] / W[:3])
                ori_err_r = jnp.linalg.norm(f_all[3:6] / W[3:])
                R = jnp.where(
                    (pos_err_r > 1e-2) | (ori_err_r > 0.6),  0.38,
                    jnp.where(
                        (pos_err_r > 1e-3) | (ori_err_r > 0.25), 0.22,
                        jnp.where(
                            (pos_err_r > 2e-4) | (ori_err_r > 0.08), 0.12, 0.05
                        )
                    )
                )
                delta_norm = jnp.linalg.norm(delta) + 1e-18
                delta = jnp.where(delta_norm > R, delta * R / delta_norm, delta)

                # --- Vectorised 5-point line search (parallel via vmap) ---
                def _eval_alpha(alpha: Array) -> Array:
                    nc = jnp.clip(c + alpha * delta, lower, upper)
                    nf = _res(nc)
                    return jnp.dot(nf, nf)

                alpha_errs   = jax.vmap(_eval_alpha)(_ls_alphas)
                best_ls_idx  = jnp.argmin(alpha_errs)
                new_err      = alpha_errs[best_ls_idx]
                new_c        = jnp.clip(
                    c + _ls_alphas[best_ls_idx] * delta, lower, upper
                ).astype(c.dtype)

                # --- Accept / reject ---
                improved = new_err < curr_err * (1.0 - rel_imp_thr)
                c_out    = jnp.where(improved, new_c,  c)
                lam_out  = jnp.clip(
                    jnp.where(improved, lam * 0.5, lam * 3.0), 1e-10, 1e6
                )

                # --- All-time best tracking ---
                new_best_c   = jnp.where(new_err < best_err, new_c,   best_c)
                new_best_err = jnp.where(new_err < best_err, new_err, best_err)

                # Stop when converged or solver is heavily damped.
                converged = (new_best_err <= abs_err_thr) | ((curr_err - new_err) <= rel_imp_thr * curr_err)
                done_out = done | converged | (lam_out >= 1e5)
                return (c_out, lam_out, new_best_c, new_best_err, done_out), None

            def _skip_step(inner_carry):
                c, lam, best_c, best_err, done = inner_carry
                return (c, lam, best_c, best_err, done), None

            return jax.lax.cond(done, _skip_step, _active_step, carry)

        (_, _, best_c, best_err, _), _ = jax.lax.scan(
            lm_step,
            (cfg0, lam0, cfg0, init_err, jnp.array(False)),
            None,
            length=max_iter,
        )
        return best_c, best_err

    # ------------------------------------------------------------------
    # Public solve function (JIT-compiled)
    # ------------------------------------------------------------------

    @jax.jit
    def solve(
        target_pose:   jaxlie.SE3,
        rng_key:       Array,
        previous_cfg:  Array,
        sphere_center: Array,
    ) -> Array:
        """Solve diffusion-augmented IK from multiple seeds.

        Seed generation:
          - Half the seeds: Gaussian noise around ``previous_cfg`` (σ=0.05)
            for warm-starting / continuity.
          - Remaining seeds: uniform random across joint limits.
          - If ``extra_seeds`` were provided at construction, they replace
            the same number of random seeds.

        All seeds are refined in parallel via ``jax.vmap``, each running
        ``max_iter`` Levenberg-Marquardt steps compiled with ``lax.scan``.

        Winner selection: lowest LM best residual norm across all seeds.

        Args:
            target_pose:   Desired end-effector SE(3) in world frame.
            rng_key:       JAX PRNG key.
            previous_cfg:  Warm-start / previous solution (n_act,).
            sphere_center: Dynamic obstacle sphere centre (3,).

        Returns:
            Best joint configuration found, shape (n_act,).
        """
        n_warm   = max(1, num_seeds // 2)
        max_extra = max(0, num_seeds - n_warm)
        used_extra_seeds = None if extra_seeds is None else extra_seeds[:max_extra]
        n_extra  = 0 if used_extra_seeds is None else used_extra_seeds.shape[0]
        n_random = max(0, num_seeds - n_warm - n_extra)

        key_warm, key_random = jax.random.split(rng_key)

        warm_seeds = jnp.clip(
            previous_cfg[None, :] + jax.random.normal(key_warm, (n_warm, n_act)) * 0.05,
            lower, upper,
        )
        warm_seeds = jnp.where(fixed_joint_mask[None], previous_cfg[None], warm_seeds)

        random_seeds = jax.random.uniform(
            key_random, (max(n_random, 1), n_act), minval=lower, maxval=upper
        )
        random_seeds = jnp.where(fixed_joint_mask[None], previous_cfg[None], random_seeds)
        if n_random == 0:
            random_seeds = random_seeds[:0]  # empty

        parts = [warm_seeds, random_seeds]
        if used_extra_seeds is not None:
            parts.insert(1, used_extra_seeds)
        seeds = jnp.concatenate(parts, axis=0)  # (num_seeds, n_act)

        # --- Parallel multi-seed LM (vmapped over seeds) ---
        all_cfgs, all_errs = jax.vmap(
            lambda c: _lm_solve_single(c, target_pose, sphere_center, robot)
        )(seeds)  # (num_seeds, n_act), (num_seeds,)

        # --- Winner selection (reuse LM best residual, avoid extra scoring pass) ---
        best_idx = jnp.argmin(all_errs)
        return all_cfgs[best_idx]

    return solve
