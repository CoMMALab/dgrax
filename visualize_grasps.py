"""Visualize grasp diffusion predictions.

Loads a mesh object (Mug by default), runs diffusion-based grasp sampling,
and visualizes the predicted grasps in a viser scene.

Run from grasp-diffusion-jax/ directory:
    python visualize_grasps.py
    python visualize_grasps.py --object Banana
    python visualize_grasps.py --n-grasps 20
"""

import argparse
import os
import random
import sys

import numpy as np
import trimesh
import viser
import yaml
from flax import nnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib_nn.meta_modules import MetaSE3DiffField

JAX_WEIGHTS = os.path.join(os.path.dirname(__file__), "runs-dir", "jax_weights", "ae_ckpt_best_jax.npz")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "train.yml")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data-dir")
MESH_DIR = os.path.join(DATA_DIR, "meshes")
PC_DIR = os.path.join(DATA_DIR, "mesh_sampled_pc")

DATA_SCALE = 8.0
OBJECT_POSITION = np.array([0.5, 0.0, 0.05])


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def list_objects() -> list[str]:
    return sorted(os.listdir(MESH_DIR))


def load_mesh(object_name: str) -> trimesh.Trimesh:
    obj_dir = os.path.join(MESH_DIR, object_name)
    obj_files = [f for f in os.listdir(obj_dir) if f.endswith(".obj")]
    if not obj_files:
        raise FileNotFoundError(f"No .obj files in {obj_dir}")
    mesh = trimesh.load(os.path.join(obj_dir, obj_files[0]), force="mesh")
    return mesh


def load_pointcloud(object_name: str) -> np.ndarray:
    pc_obj_dir = os.path.join(PC_DIR, object_name)
    npy_files = [f for f in os.listdir(pc_obj_dir) if f.endswith(".npy")]
    if not npy_files:
        raise FileNotFoundError(f"No .npy files in {pc_obj_dir}")
    return np.load(os.path.join(pc_obj_dir, random.choice(npy_files))).astype(np.float32)


# ---------------------------------------------------------------------------
# Model loading (mirrors scripts/jax_inference.py)
# ---------------------------------------------------------------------------

def _set_leaf(obj, path_parts, value):
    import jax.numpy as jnp
    if not path_parts:
        return
    attr = path_parts[0]
    rest = path_parts[1:]
    child = obj[int(attr)] if attr.isdigit() else getattr(obj, attr)
    if not rest:
        child.value = jnp.array(value, dtype=jnp.float32)
    else:
        _set_leaf(child, rest, value)


def load_weights(model: MetaSE3DiffField, npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    print(f"Loading {len(data.files)} arrays from {npz_path}")
    loaded = skipped = 0
    for key in data.files:
        parts = key.split(".")
        remapped = []
        i = 0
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
        import jax.numpy as jnp
        model.points_gripper.value = jnp.array(data["points_gripper"], dtype=jnp.float32)
    print(f"  Loaded: {loaded}   Skipped: {skipped}")


def build_model(cfg: dict, samp_cfg: dict) -> MetaSE3DiffField:
    rngs = nnx.Rngs(0)
    model = MetaSE3DiffField(net_cfg=cfg["model"]["network"], samp_cfg=samp_cfg, rngs=rngs)
    load_weights(model, JAX_WEIGHTS)
    return model


# ---------------------------------------------------------------------------
# Gripper geometry (trimesh)
# ---------------------------------------------------------------------------

def make_gripper_trimesh(scale: float = 1.0) -> trimesh.Trimesh:
    """Build a Panda finger gripper as a trimesh (in model-local frame)."""
    midz = 0.066 * scale
    endz = 0.11217 * scale
    x_off = 0.041 * scale
    r = 0.002 * scale
    finger_h = endz - midz

    def cyl(radius, height, translation, rotation_axis=None):
        c = trimesh.creation.cylinder(radius=radius, height=height, sections=8)
        if rotation_axis is not None:
            angle, axis = rotation_axis
            c.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))
        c.apply_translation(translation)
        return c

    parts = [
        cyl(r, midz,     [0,      0, midz / 2]),                          # stem
        cyl(r, 2*x_off,  [0,      0, midz],     (np.pi/2, [0, 1, 0])),   # crossbar
        cyl(r, finger_h, [ x_off, 0, midz + finger_h / 2]),              # left finger
        cyl(r, finger_h, [-x_off, 0, midz + finger_h / 2]),              # right finger
    ]
    gripper = trimesh.util.concatenate(parts)
    return gripper


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object", default="Mug",
                        help=f"Object name. Available: {list_objects()}")
    parser.add_argument("--n-points", type=int, default=1024,
                        help="Point cloud points shown.")
    parser.add_argument("--n-grasps", type=int, default=10,
                        help="Number of grasps to sample from the diffusion model.")
    parser.add_argument("--use-presampled", action="store_true", default=True)
    parser.add_argument("--sample-from-mesh", dest="use_presampled",
                        action="store_false")
    parser.add_argument("--pointcloud", default=None,
                        help="Path to a .ply file to override the pointcloud input.")
    parser.add_argument("--pc-scale", type=float, default=1.0,
                        help="Scale factor applied to an override pointcloud (default: 1.0).")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load mesh (mm → m, centred) — skipped when overriding pointcloud
    # ------------------------------------------------------------------
    mesh = None
    if args.pointcloud is None:
        print(f"Object: {args.object}")
        mesh = load_mesh(args.object)
        mesh.vertices *= 0.001
        mesh.vertices -= mesh.vertices.mean(axis=0)

    # ------------------------------------------------------------------
    # Load / sample point cloud (already in metres, centre it)
    # ------------------------------------------------------------------
    if args.pointcloud is not None:
        pc_mesh = trimesh.load(args.pointcloud)
        if hasattr(pc_mesh, "vertices"):
            full_pc = np.array(pc_mesh.vertices, dtype=np.float32)
        else:
            full_pc = np.array(pc_mesh.vertices, dtype=np.float32)
        full_pc *= args.pc_scale
        full_pc -= full_pc.mean(axis=0)
        print(f"Loaded pointcloud from {args.pointcloud} ({len(full_pc)} points, scale={args.pc_scale})")
    elif args.use_presampled and os.path.isdir(os.path.join(PC_DIR, args.object)):
        full_pc = load_pointcloud(args.object)
        full_pc -= full_pc.mean(axis=0)
    else:
        points, _ = trimesh.sample.sample_surface(mesh, max(args.n_points * 10, 10000))
        full_pc = points.astype(np.float32)

    n_show = min(args.n_points, len(full_pc))
    pc_display = full_pc[np.random.choice(len(full_pc), n_show, replace=False)]

    # ------------------------------------------------------------------
    # Build model and sample grasps
    # ------------------------------------------------------------------
    print("Loading model...")
    cfg = yaml.safe_load(open(CONFIG_PATH))
    samp_cfg = cfg["model"]["sampler"]
    model = build_model(cfg, samp_cfg)

    print(f"Sampling {args.n_grasps} grasps via diffusion (T={samp_cfg['T']}, T_fit={samp_cfg['T_fit']})...")
    # Model was trained with pc scaled by DATA_SCALE
    pc_model = full_pc[:1024] * DATA_SCALE  # (1024, 3) in model units
    H_grasps = model.sample_grasps({"pc_surf": pc_model}, num_samples=args.n_grasps)
    H_grasps = np.array(H_grasps)  # (N, 4, 4)

    # Evaluate energy at final samples (model units, near t=0)
    import jax.numpy as jnp
    model.precompute_pc_feats(jnp.array(pc_model[None]))  # add batch dim
    k_eval = jnp.full((len(H_grasps),), 1e-3)
    energies = np.array(model(jnp.array(H_grasps), k_eval)).flatten()
    model.unset_precompute()

    # Convert grasp translations from model units back to metres
    H_grasps[:, :3, 3] /= DATA_SCALE

    t = H_grasps[:, :3, 3]
    print(f"\nGrasp translations (metres) and energy (idx, x, y, z, norm, energy):")
    for i, (ti, e) in enumerate(zip(t, energies)):
        print(f"  {i:3d}  {ti[0]:+8.4f}  {ti[1]:+8.4f}  {ti[2]:+8.4f}  {np.linalg.norm(ti):8.4f}  {e:+9.4f}")
    print(f"       {'min':8}  {t.min(0)[0]:+8.4f}  {t.min(0)[1]:+8.4f}  {t.min(0)[2]:+8.4f}")
    print(f"       {'max':8}  {t.max(0)[0]:+8.4f}  {t.max(0)[1]:+8.4f}  {t.max(0)[2]:+8.4f}")
    print(f"       {'mean':8}  {t.mean(0)[0]:+8.4f}  {t.mean(0)[1]:+8.4f}  {t.mean(0)[2]:+8.4f}")
    print(f"       {'std':8}  {t.std(0)[0]:8.4f}  {t.std(0)[1]:8.4f}  {t.std(0)[2]:8.4f}")
    print(f"\nEnergy: min={energies.min():+.4f}  max={energies.max():+.4f}  "
          f"mean={energies.mean():+.4f}  std={energies.std():.4f}")
    print(f"Sampled {len(H_grasps)} grasps.")

    # ------------------------------------------------------------------
    # Viser scene
    # ------------------------------------------------------------------
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)

    # Object mesh (only when loaded from a named object)
    if mesh is not None:
        server.scene.add_mesh_trimesh("/object/mesh", mesh, position=tuple(OBJECT_POSITION))

    # Point cloud
    pc_world = pc_display + OBJECT_POSITION
    colors = np.tile(np.array([[0, 180, 255]], dtype=np.uint8), (n_show, 1))
    server.scene.add_point_cloud("/object/pointcloud", points=pc_world,
                                 colors=colors, point_size=0.003)

    # Grasps
    gripper_template = make_gripper_trimesh(scale=1.0)
    for i, H in enumerate(H_grasps):
        g = gripper_template.copy()
        g.apply_transform(H)
        # Shift to object position in the scene
        g.apply_translation(OBJECT_POSITION)
        # Colour by index: blue → green
        t = i / max(len(H_grasps) - 1, 1)
        color = np.array([0, int(255 * t), int(255 * (1 - t))], dtype=np.uint8)
        g.visual = trimesh.visual.ColorVisuals(mesh=g)
        g.visual.vertex_colors = np.tile(
            np.array([*color, 220], dtype=np.uint8), (len(g.vertices), 1)
        )
        server.scene.add_mesh_trimesh(f"/grasps/grasp_{i:03d}", g)

    source_label = args.pointcloud if args.pointcloud else args.object
    print(
        f"\nViser running at http://localhost:8080\n"
        f"  Source  : {source_label}  ({n_show} pts shown)\n"
        f"  Grasps  : {len(H_grasps)}\n"
        "Press Ctrl-C to exit."
    )

    import time
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
