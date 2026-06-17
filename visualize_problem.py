"""Visualize grasp diffusion problem setup.

Loads a mesh object (Mug by default) and the Panda robot in a viser scene.
The object is shown as both a mesh and a point cloud (as the diffusion model sees it).

Run from grasp-diffusion-jax/ directory:
    python visualize_problem.py
    python visualize_problem.py --object Banana
    python visualize_problem.py --object Mug --n-points 2048
"""

import argparse
import os
import random

import numpy as np
import trimesh
import viser
import yourdfpy
from viser.extras import ViserUrdf

pyroffi_DIR = os.path.join(os.path.dirname(__file__), "..", "pyroffi")
PANDA_URDF_PATH = os.path.join(pyroffi_DIR, "resources", "panda", "panda_spherized.urdf")
PANDA_MESH_DIR = os.path.join(pyroffi_DIR, "resources", "panda", "meshes")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data-dir")
MESH_DIR = os.path.join(DATA_DIR, "meshes")
PC_DIR = os.path.join(DATA_DIR, "mesh_sampled_pc")

# Place the object on the table in front of the robot.
OBJECT_POSITION = np.array([0.5, 0.0, 0.05])


def list_objects() -> list[str]:
    return sorted(os.listdir(MESH_DIR))


def load_mesh(object_name: str) -> trimesh.Trimesh:
    """Load one .obj mesh from the object's mesh directory."""
    obj_dir = os.path.join(MESH_DIR, object_name)
    obj_files = [f for f in os.listdir(obj_dir) if f.endswith(".obj")]
    if not obj_files:
        raise FileNotFoundError(f"No .obj files in {obj_dir}")
    path = os.path.join(obj_dir, obj_files[0])
    mesh = trimesh.load(path, force="mesh")
    return mesh


def load_pointcloud(object_name: str) -> np.ndarray:
    """Load a pre-sampled point cloud .npy file for the object."""
    pc_obj_dir = os.path.join(PC_DIR, object_name)
    npy_files = [f for f in os.listdir(pc_obj_dir) if f.endswith(".npy")]
    if not npy_files:
        raise FileNotFoundError(f"No .npy files in {pc_obj_dir}")
    path = os.path.join(pc_obj_dir, random.choice(npy_files))
    return np.load(path).astype(np.float32)


def sample_pointcloud_from_mesh(mesh: trimesh.Trimesh, n_points: int) -> np.ndarray:
    """Sample a surface point cloud from the mesh."""
    points, _ = trimesh.sample.sample_surface(mesh, n_points)
    return points.astype(np.float32)


def center_geometry(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return centred points and the centroid used."""
    centroid = points.mean(axis=0)
    return points - centroid, centroid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--object",
        default="Mug",
        help=f"Object name. Available: {list_objects()}",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=1024,
        help="Number of point cloud points shown (sub-sampled from the full cloud).",
    )
    parser.add_argument(
        "--use-presampled",
        action="store_true",
        default=True,
        help="Use pre-sampled point clouds from data-dir (default: True).",
    )
    parser.add_argument(
        "--sample-from-mesh",
        dest="use_presampled",
        action="store_false",
        help="Sample point cloud directly from the mesh instead of using pre-sampled data.",
    )
    args = parser.parse_args()

    print(f"Object: {args.object}")

    # ------------------------------------------------------------------
    # Load mesh
    # ------------------------------------------------------------------
    mesh = load_mesh(args.object)
    print(f"Mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    # Meshes are stored in millimetres; the robot URDF is in metres.
    mesh.vertices *= 0.001

    # Centre the mesh around its centroid so it sits nicely in the scene.
    mesh_centroid = mesh.vertices.mean(axis=0)
    mesh.vertices -= mesh_centroid

    # ------------------------------------------------------------------
    # Load / sample point cloud
    # ------------------------------------------------------------------
    if args.use_presampled and os.path.isdir(os.path.join(PC_DIR, args.object)):
        full_pc = load_pointcloud(args.object)
        print(f"Pre-sampled point cloud: {full_pc.shape[0]} points")
        # Pre-sampled PCs are already in metres; just centre to match the mesh.
        full_pc -= full_pc.mean(axis=0)
    else:
        full_pc = sample_pointcloud_from_mesh(mesh, max(args.n_points * 10, 10000))
        print(f"Mesh-sampled point cloud: {full_pc.shape[0]} points")

    # Sub-sample to the requested display count.
    n_show = min(args.n_points, len(full_pc))
    idx = np.random.choice(len(full_pc), n_show, replace=False)
    pc_display = full_pc[idx]

    # ------------------------------------------------------------------
    # Viser scene
    # ------------------------------------------------------------------
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)

    # Robot (spherized Panda from pyroffi)
    import pyroffi as pk

    urdf = yourdfpy.URDF.load(PANDA_URDF_PATH, mesh_dir=PANDA_MESH_DIR)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")

    robot = pk.Robot.from_urdf(urdf)
    neutral_cfg = (robot.joints.lower_limits + robot.joints.upper_limits) / 2.0
    urdf_vis.update_cfg(np.array(neutral_cfg))

    # Object mesh
    server.scene.add_mesh_trimesh(
        "/object/mesh",
        mesh,
        position=tuple(OBJECT_POSITION),
        wxyz=(1, 0, 0, 0),
    )

    # Point cloud (what the diffusion model sees)
    pc_world = pc_display + OBJECT_POSITION
    colors = np.tile(np.array([[0, 180, 255]], dtype=np.uint8), (n_show, 1))
    server.scene.add_point_cloud(
        "/object/pointcloud",
        points=pc_world,
        colors=colors,
        point_size=0.003,
    )

    print(
        f"\nViser running at http://localhost:8080\n"
        f"  Object   : {args.object}  ({n_show} pts shown)\n"
        f"  Position : {OBJECT_POSITION}\n"
        "Press Ctrl-C to exit."
    )

    # Keep alive
    import time
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
