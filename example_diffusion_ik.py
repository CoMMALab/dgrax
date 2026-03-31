"""Interactive diffusion-augmented IK example for the Panda robot.

Demonstrates the diffusion-augmented IK solver from diffusion_ik.py.
Move the target transform to guide the gripper; move the obstacle sphere
into the robot's path to see collision avoidance in action.

The IK objective is:

    L(q) = pos_weight  * ||pos_error||²
          + ori_weight  * ||ori_error||²
          + diff_weight * E(FK_hand(q))    ← diffusion model energy
          + coll_weight * C(q)             ← collision penalty

The diffusion energy guides the solver toward high-quality grasp
configurations for the loaded object even as the target moves.

Run from the grasp-diffusion-jax/ directory::

    python example_diffusion_ik.py
    python example_diffusion_ik.py --object Mug --n-grasps 10
    python example_diffusion_ik.py --diff-weight 0.2 --num-seeds 48
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Prevent JAX from pre-allocating the full GPU memory pool upfront.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import trimesh
import viser
import yaml
import yourdfpy
from flax import nnx
from viser.extras import ViserUrdf

# ---------------------------------------------------------------------------
# Path setup: make pyronot and lib_nn importable
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYRONOT_SRC = os.path.join(_HERE, "..", "pyronot", "src")
if _PYRONOT_SRC not in sys.path:
    sys.path.insert(0, _PYRONOT_SRC)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pyronot as pk
from pyronot.collision import Box, RobotCollision, Sphere, collide
from pyronot._robot_srdf_parser import read_disabled_collisions_from_srdf

from lib_nn.meta_modules import MetaVnnEbmSe3
from diffusion_ik import DATA_SCALE, K_NOISE_EVAL, generate_diffusion_seeds, make_diffusion_ik_solver

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PYRONOT_RESOURCES = os.path.join(_HERE, "..", "pyronot", "resources")
PANDA_URDF  = os.path.join(_PYRONOT_RESOURCES, "panda", "panda_spherized.urdf")
PANDA_SRDF  = os.path.join(_PYRONOT_RESOURCES, "panda", "panda.srdf")

_GRASP_DIR  = _HERE
JAX_WEIGHTS = os.path.join(_GRASP_DIR, "runs-dir", "jax_weights", "ae_ckpt_best_jax.npz")
CONFIG_PATH = os.path.join(_GRASP_DIR, "configs", "train.yml")
DATA_DIR    = os.path.join(_GRASP_DIR, "data-dir")
MESH_DIR    = os.path.join(DATA_DIR, "meshes")
PC_DIR      = os.path.join(DATA_DIR, "mesh_sampled_pc")

# Fixed finger joints (kept at mid-range)
FIXED_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
HAND_LINK_NAME    = "panda_hand"

# Object is placed here in world frame (x forward, z up)
OBJECT_WORLD_POS = np.array([0.55, 0.0, 0.12], dtype=np.float32)

# Initial target EE position
TARGET_INIT_POS  = (0.55, 0.0, 0.30)
TARGET_INIT_WXYZ = (0.0, 0.0, 1.0, 0.0)   # pointing down

# Initial obstacle sphere position (far away)
OBSTACLE_INIT_POS = (0.30, 0.40, 0.30)
OBSTACLE_RADIUS   = 0.08  # metres


# ---------------------------------------------------------------------------
# Helpers — mirrored from visualize_grasps.py
# ---------------------------------------------------------------------------

def _list_objects() -> list[str]:
    if not os.path.isdir(MESH_DIR):
        return []
    return sorted(os.listdir(MESH_DIR))


def _load_mesh(object_name: str) -> trimesh.Trimesh:
    obj_dir = os.path.join(MESH_DIR, object_name)
    obj_files = [f for f in os.listdir(obj_dir) if f.endswith(".obj")]
    if not obj_files:
        raise FileNotFoundError(f"No .obj in {obj_dir}")
    mesh = trimesh.load(os.path.join(obj_dir, obj_files[0]), force="mesh")
    mesh.vertices *= 0.001          # mm → m
    mesh.vertices -= mesh.vertices.mean(axis=0)   # centre
    return mesh


def _load_pointcloud(object_name: str) -> np.ndarray:
    import random
    pc_dir = os.path.join(PC_DIR, object_name)
    npy_files = [f for f in os.listdir(pc_dir) if f.endswith(".npy")]
    if not npy_files:
        raise FileNotFoundError(f"No .npy in {pc_dir}")
    pc = np.load(os.path.join(pc_dir, random.choice(npy_files))).astype(np.float32)
    pc -= pc.mean(axis=0)
    return pc


def _load_weights(model: MetaVnnEbmSe3, npz_path: str):
    """Load JAX weights into model (mirrors visualize_grasps.py)."""
    data = np.load(npz_path, allow_pickle=True)

    def _set_leaf(obj, path_parts, value):
        if not path_parts:
            return
        attr = path_parts[0]
        rest = path_parts[1:]
        child = obj[int(attr)] if attr.isdigit() else getattr(obj, attr)
        if not rest:
            child.value = jnp.array(value, dtype=jnp.float32)
        else:
            _set_leaf(child, rest, value)

    loaded = skipped = 0
    for key in data.files:
        parts = key.split(".")
        remapped, i = [], 0
        while i < len(parts):
            p = parts[i]
            if (
                i + 1 < len(parts)
                and parts[i + 1].isdigit()
                and p in ("time_embed", "x_embed", "energy_net")
            ):
                remapped += [p, "layers"]
                i += 1
            else:
                remapped.append(p)
                i += 1
        try:
            _set_leaf(model, remapped, data[key])
            loaded += 1
        except Exception:
            skipped += 1
    if "points_gripper" in data:
        model.points_gripper.value = jnp.array(data["points_gripper"], dtype=jnp.float32)
    print(f"  Loaded {loaded} arrays, skipped {skipped}.")


def _build_model(cfg: dict, samp_cfg: dict) -> MetaVnnEbmSe3:
    rngs  = nnx.Rngs(0)
    model = MetaVnnEbmSe3(net_cfg=cfg["model"]["network"], samp_cfg=samp_cfg, rngs=rngs)
    _load_weights(model, JAX_WEIGHTS)
    return model


def _make_gripper_trimesh(scale: float = 1.0) -> trimesh.Trimesh:
    """Panda finger gripper as trimesh (mirrors visualize_grasps.py)."""
    midz = 0.066 * scale;  endz = 0.11217 * scale
    x_off = 0.041 * scale; r    = 0.002  * scale
    fh = endz - midz

    def cyl(rad, h, tr, rot=None):
        c = trimesh.creation.cylinder(radius=rad, height=h, sections=8)
        if rot is not None:
            angle, axis = rot
            c.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))
        c.apply_translation(tr)
        return c

    return trimesh.util.concatenate([
        cyl(r, midz,    [0,      0, midz / 2]),
        cyl(r, 2*x_off, [0,      0, midz],    (np.pi/2, [0, 1, 0])),
        cyl(r, fh,      [ x_off, 0, midz + fh / 2]),
        cyl(r, fh,      [-x_off, 0, midz + fh / 2]),
    ])


def _read_disabled_pairs(srdf_path: str) -> tuple:
    if not os.path.exists(srdf_path):
        return ()
    try:
        pairs = read_disabled_collisions_from_srdf(srdf_path)
        return tuple(
            (str(p["link1"]), str(p["link2"]))
            for p in pairs
            if p.get("link1") and p.get("link2")
        )
    except Exception as e:
        print(f"Warning: SRDF parse failed: {e}")
        return ()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Interactive diffusion-augmented IK for Panda."
    )
    parser.add_argument("--object", default="Mug",
                        help="Object name to load (must exist in data-dir/meshes/).")
    parser.add_argument("--n-grasps", type=int, default=8,
                        help="Diffusion grasp samples shown (and used as IK seeds).")
    parser.add_argument("--diff-seed-samples", type=int, default=4,
                        help="Number of diffusion grasps to IK pre-solve for extra seeds (0 disables).")
    parser.add_argument("--num-seeds", type=int, default=8,
                        help="Total IK seeds per solve.")
    parser.add_argument("--max-iter", type=int, default=12,
                        help="LM iterations per seed (compiled into lax.scan).")
    parser.add_argument("--line-search-points", type=int, default=3,
                        help="Line-search candidates per LM step (1-5; fewer is faster).")
    parser.add_argument("--diff-weight", type=float, default=1e8,
                        help="Weight on diffusion energy in IK objective.")
    parser.add_argument("--coll-weight", type=float, default=0,
                        help="Weight on collision penalty.")
    parser.add_argument("--pos-weight", type=float, default=1)
    parser.add_argument("--ori-weight", type=float, default=0)
    parser.add_argument("--no-diff-seeds", action="store_true",
                        help="Skip IK pre-solve for diffusion seeds (faster startup).")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Robot setup
    # ------------------------------------------------------------------
    print("Loading Panda robot...")
    if not os.path.exists(PANDA_URDF):
        raise FileNotFoundError(f"Spherized URDF not found: {PANDA_URDF}")

    urdf       = yourdfpy.URDF.load(PANDA_URDF)
    robot      = pk.Robot.from_urdf(urdf)
    ign_pairs  = _read_disabled_pairs(PANDA_SRDF)
    robot_coll = RobotCollision.from_urdf(urdf, user_ignore_pairs=ign_pairs)

    hand_link_index = robot.links.names.index(HAND_LINK_NAME)
    fixed_joint_mask = jnp.array(
        [name in FIXED_JOINT_NAMES for name in robot.joints.actuated_names],
        dtype=jnp.bool_,
    )
    lo = jnp.array(robot.joints.lower_limits, dtype=jnp.float32)
    hi = jnp.array(robot.joints.upper_limits, dtype=jnp.float32)

    # ------------------------------------------------------------------
    # Object & point cloud
    # ------------------------------------------------------------------
    print(f"Loading object: {args.object}")
    mesh   = _load_mesh(args.object)
    full_pc = _load_pointcloud(args.object)

    # Model expects 1024 points scaled by DATA_SCALE
    pc_model = full_pc[:1024] * DATA_SCALE   # (1024, 3) in model units

    # Object world pose: identity rotation, translate to OBJECT_WORLD_POS
    obj_pose = jaxlie.SE3.from_rotation_and_translation(
        rotation=jaxlie.SO3.identity(),
        translation=jnp.array(OBJECT_WORLD_POS, dtype=jnp.float32),
    )

    # ------------------------------------------------------------------
    # Diffusion model
    # ------------------------------------------------------------------
    print("Loading diffusion model...")
    cfg_yaml  = yaml.safe_load(open(CONFIG_PATH))
    samp_cfg  = cfg_yaml["model"]["sampler"]
    model     = _build_model(cfg_yaml, samp_cfg)

    print("Precomputing point-cloud features...")
    model.precompute_pc_feats(jnp.array(pc_model[None]))   # (1, 1024, 3)

    # Evaluate energy of diffusion samples for display
    print(f"Sampling {args.n_grasps} diffusion grasps (T={samp_cfg['T']}, T_fit={samp_cfg['T_fit']})...")
    H_grasps_model = np.array(
        model.sample_grasps({"pc_surf": pc_model}, num_samples=args.n_grasps)
    )
    H_grasps_metres       = H_grasps_model.copy()
    H_grasps_metres[:, :3, 3] /= DATA_SCALE

    model.precompute_pc_feats(jnp.array(pc_model[None]))   # sample_grasps clears latent
    k_eval    = jnp.full((len(H_grasps_model),), K_NOISE_EVAL)
    energies  = np.array(model(jnp.array(H_grasps_model), k_eval)).flatten()
    print(f"  Energy: min={energies.min():.3f}  max={energies.max():.3f}  mean={energies.mean():.3f}")

    # ------------------------------------------------------------------
    # IK seeds from diffusion samples
    # ------------------------------------------------------------------
    # No static obstacles (we have only the dynamic sphere in this demo)
    static_obs = []

    extra_seeds = None
    n_pre_solve = max(0, min(args.diff_seed_samples, args.n_grasps))
    if not args.no_diff_seeds and n_pre_solve > 0:
        print(
            "Pre-solving IK for diffusion seeds "
            f"({n_pre_solve} grasp(es), first call compiles fused JAX LM solver)..."
        )
        extra_seeds = generate_diffusion_seeds(
            model          = model,
            robot          = robot,
            robot_coll     = robot_coll,
            hand_link_index= hand_link_index,
            obj_pose       = obj_pose,
            pc_model       = pc_model,
            static_obs_geoms = static_obs,
            num_samples    = n_pre_solve,
            ik_seeds       = 8,
            ik_iters       = 30,
            obstacle_sphere_center = jnp.array(OBSTACLE_INIT_POS, dtype=jnp.float32),
            obstacle_sphere_radius = OBSTACLE_RADIUS,
            pos_weight     = args.pos_weight,
            ori_weight     = args.ori_weight,
            diffusion_weight = args.diff_weight,
            collision_weight = args.coll_weight,
        )
        print(f"  Generated {extra_seeds.shape[0]} diffusion IK seeds.")
    elif args.no_diff_seeds:
        print("Skipping diffusion IK seed pre-solve (--no-diff-seeds set).")
    elif args.n_grasps > 0:
        print("Skipping diffusion IK seed pre-solve (requested 0 --diff-seed-samples).")

    # ------------------------------------------------------------------
    # Build diffusion-augmented IK solver
    # ------------------------------------------------------------------
    # sample_grasps (called above) clears the latent; restore before building solver
    model.precompute_pc_feats(jnp.array(pc_model[None]))

    print("Building diffusion-augmented IK solver (first call will compile)...")
    solve = make_diffusion_ik_solver(
        robot                  = robot,
        hand_link_index        = hand_link_index,
        robot_coll             = robot_coll,
        model                  = model,
        obj_pose               = obj_pose,
        static_obs_geoms       = static_obs,
        obstacle_sphere_radius = OBSTACLE_RADIUS,
        pos_weight             = args.pos_weight,
        ori_weight             = args.ori_weight,
        diffusion_weight       = args.diff_weight,
        collision_weight       = args.coll_weight,
        num_seeds              = args.num_seeds,
        max_iter               = args.max_iter,
        extra_seeds            = extra_seeds,
        fixed_joint_mask       = fixed_joint_mask,
        line_search_points     = args.line_search_points,
    )

    # Explicitly compile once so interactive loop timings reflect steady-state runtime.
    print("JIT warmup solve (compile + first execution)...")
    warm_target = jaxlie.SE3.from_rotation_and_translation(
        rotation=jaxlie.SO3(wxyz=jnp.array(TARGET_INIT_WXYZ, dtype=jnp.float32)),
        translation=jnp.array(TARGET_INIT_POS, dtype=jnp.float32),
    )
    warm_sphere = jnp.array(OBSTACLE_INIT_POS, dtype=jnp.float32)
    warm_cfg0 = (lo + hi) / 2.0
    warm_key = jax.random.PRNGKey(123)
    t_warm = time.perf_counter()
    warm_cfg = solve(warm_target, warm_key, warm_cfg0, warm_sphere)
    warm_cfg.block_until_ready()
    print(f"  Warmup done in {(time.perf_counter() - t_warm) * 1000.0:.1f} ms")

    # ------------------------------------------------------------------
    # Viser scene
    # ------------------------------------------------------------------
    server   = viser.ViserServer(host=args.host, port=args.port)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")

    # Grid / floor
    server.scene.add_grid("/scene/floor", width=2.0, height=2.0, cell_size=0.1)

    # Object mesh
    obj_pos_tuple = tuple(float(v) for v in OBJECT_WORLD_POS)
    server.scene.add_mesh_trimesh("/scene/object/mesh", mesh, position=obj_pos_tuple)

    # Point cloud
    pc_world  = full_pc[:1024] + OBJECT_WORLD_POS
    pc_colors = np.tile(np.array([[0, 160, 255]], dtype=np.uint8), (len(pc_world), 1))
    server.scene.add_point_cloud("/scene/object/pc", points=pc_world,
                                 colors=pc_colors, point_size=0.003)

    # Diffusion grasp samples
    gripper_tmpl = _make_gripper_trimesh(scale=1.0)
    for i, (H, e) in enumerate(zip(H_grasps_metres, energies)):
        g = gripper_tmpl.copy()
        g.apply_transform(H)
        g.apply_translation(OBJECT_WORLD_POS)
        t = i / max(len(H_grasps_metres) - 1, 1)
        # Colour by energy: red (high) → green (low)
        e_norm = float(np.clip((e - energies.min()) / (energies.max() - energies.min() + 1e-6), 0, 1))
        color  = np.array([int(255*e_norm), int(255*(1-e_norm)), 0], dtype=np.uint8)
        g.visual = trimesh.visual.ColorVisuals(mesh=g)
        g.visual.vertex_colors = np.tile(np.array([*color, 180], dtype=np.uint8), (len(g.vertices), 1))
        server.scene.add_mesh_trimesh(f"/scene/grasps/grasp_{i:03d}", g)

    # Interactive target transform handle
    target_handle = server.scene.add_transform_controls(
        "/ik_target",
        scale   = 0.18,
        position= TARGET_INIT_POS,
        wxyz    = TARGET_INIT_WXYZ,
    )

    # Interactive obstacle sphere handle
    obstacle_handle = server.scene.add_transform_controls(
        "/obstacle_sphere",
        scale   = 0.12,
        position= OBSTACLE_INIT_POS,
        wxyz    = (1.0, 0.0, 0.0, 0.0),
    )

    # Obstacle sphere mesh (visual)
    obs_sphere_mesh = trimesh.creation.icosphere(radius=OBSTACLE_RADIUS, subdivisions=2)
    obs_sphere_mesh.visual.vertex_colors = np.tile(
        np.array([255, 80, 0, 160], dtype=np.uint8), (len(obs_sphere_mesh.vertices), 1)
    )
    obstacle_mesh_node = server.scene.add_mesh_trimesh(
        "/obstacle_sphere/mesh", obs_sphere_mesh
    )

    # ------------------------------------------------------------------
    # GUI diagnostics panel
    # ------------------------------------------------------------------
    with server.gui.add_folder("Solver"):
        seeds_label  = server.gui.add_text("Seeds", initial_value=str(args.num_seeds), disabled=True)
        iter_label   = server.gui.add_text("LM iters / seed", initial_value=str(args.max_iter), disabled=True)
        dw_label     = server.gui.add_text("Diffusion weight", initial_value=str(args.diff_weight), disabled=True)

    with server.gui.add_folder("IK Diagnostics"):
        elapsed_h   = server.gui.add_number("Elapsed (ms)",        initial_value=0.0, step=0.1, disabled=True)
        pos_err_h   = server.gui.add_number("Position error (mm)", initial_value=0.0, step=0.01, disabled=True)
        rot_err_h   = server.gui.add_number("Rotation error (rad)",initial_value=0.0, step=0.001, disabled=True)
        energy_h    = server.gui.add_number("Diffusion energy",    initial_value=0.0, step=0.001, disabled=True)
        coll_dist_h = server.gui.add_number("Sphere dist (mm)",    initial_value=0.0, step=0.1, disabled=True)
        coll_free_h = server.gui.add_number("Coll-free (1/0)",     initial_value=1.0, step=1.0, disabled=True)
        task_cost_h = server.gui.add_number("Task cost",           initial_value=0.0, step=0.001, disabled=True)
        diff_cost_h = server.gui.add_number("Diff energy cost",    initial_value=0.0, step=0.001, disabled=True)
        total_h     = server.gui.add_number("Total cost",          initial_value=0.0, step=0.001, disabled=True)

    print(f"\nViser: http://{args.host}:{args.port}")
    print(f"Object: {args.object}   Diffusion weight: {args.diff_weight}")
    print("First solve will trigger JIT compilation (may take ~30 s).\n")

    # ------------------------------------------------------------------
    # Collision signed-distance helper (for display, not inside IK)
    # ------------------------------------------------------------------
    _coll_vs_world = jax.vmap(collide, in_axes=(-2, None), out_axes=-2)
    _COLL_EPS = 0.005
    graphdef_eval, state_eval = nnx.split(model)
    model_eval = nnx.merge(graphdef_eval, state_eval)

    @jax.jit
    def _min_sphere_dist(cfg: jnp.ndarray, sphere_ctr: jnp.ndarray) -> jnp.ndarray:
        coll_geom  = robot_coll.at_config(robot, cfg)
        dyn_sphere = Sphere.from_center_and_radius(
            center=sphere_ctr,
            radius=jnp.array([OBSTACLE_RADIUS], dtype=jnp.float32),
        )
        dists = _coll_vs_world(coll_geom, dyn_sphere.broadcast_to((1,)))
        return jnp.min(dists)

    @jax.jit
    def _diffusion_energy(cfg: jnp.ndarray) -> jnp.ndarray:
        """Evaluate diffusion energy at current config (for display)."""
        link_poses = robot.forward_kinematics(cfg)
        T_hand = jaxlie.SE3(link_poses[hand_link_index]).as_matrix()
        H_obj  = jnp.array(obj_pose.inverse().as_matrix(), dtype=jnp.float32) @ T_hand
        H_sc   = H_obj.at[:3, 3].set(H_obj[:3, 3] * DATA_SCALE)
        return model_eval(H_sc[None], jnp.full((1,), 1e-3))[0, 0]

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    rng_key = jax.random.PRNGKey(0)
    solution = (lo + hi) / 2.0  # start at mid-range config

    while True:
        # Read interactive handles
        target_pose = jaxlie.SE3.from_rotation_and_translation(
            rotation    = jaxlie.SO3(wxyz=jnp.array(target_handle.wxyz, dtype=jnp.float32)),
            translation = jnp.array(target_handle.position, dtype=jnp.float32),
        )
        sphere_center = jnp.array(obstacle_handle.position, dtype=jnp.float32)

        # Solve
        rng_key, subkey = jax.random.split(rng_key)
        t0 = time.perf_counter()
        solution = solve(target_pose, subkey, solution, sphere_center)
        solution.block_until_ready()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Compute diagnostics
        link_poses  = robot.forward_kinematics(solution)
        actual_pose = jaxlie.SE3(link_poses[hand_link_index])
        pos_err = float(jnp.linalg.norm(actual_pose.translation() - target_pose.translation()))
        rot_err = float(jnp.linalg.norm(
            (target_pose.rotation().inverse() @ actual_pose.rotation()).log()
        ))
        energy    = float(_diffusion_energy(solution))
        min_dist  = float(_min_sphere_dist(solution, sphere_center))
        task_cost = args.pos_weight * pos_err**2 + args.ori_weight * rot_err**2
        diff_cost = args.diff_weight * energy
        total_cost = task_cost + diff_cost

        # Update robot visualisation
        urdf_vis.update_cfg(np.array(solution))

        # Update GUI
        elapsed_h.value    = float(elapsed_ms)
        pos_err_h.value    = pos_err * 1000.0
        rot_err_h.value    = rot_err
        energy_h.value     = energy
        coll_dist_h.value  = min_dist * 1000.0
        coll_free_h.value  = 1.0 if min_dist > 0.0 else 0.0
        task_cost_h.value  = task_cost
        diff_cost_h.value  = diff_cost
        total_h.value      = total_cost


if __name__ == "__main__":
    main()
