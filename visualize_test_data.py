"""Visualize pre-generated grasps from test-grasps/ with the point cloud from test-pc/.

Run from grasp-diffusion-jax/ directory:
    python visualize_test_data.py
"""

import os
import sys
import time

import numpy as np
import trimesh
import viser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GRASPS_PATH = os.path.join(os.path.dirname(__file__), "test-grasps", "grasps_generated.npy")
PC_PATH = os.path.join(os.path.dirname(__file__), "test-pc", "segmented_pc.ply")

OBJECT_POSITION = np.array([0.0, 0.0, 0.0])


def load_grasps(path: str) -> np.ndarray:
    grasps = np.load(path)
    assert grasps.ndim == 3 and grasps.shape[1:] == (4, 4), \
        f"Expected (N, 4, 4) array, got {grasps.shape}"
    print(f"Loaded {len(grasps)} grasps from {path}")
    return grasps


def load_pointcloud(path: str) -> np.ndarray:
    pc_mesh = trimesh.load(path)
    if hasattr(pc_mesh, "vertices"):
        pts = np.array(pc_mesh.vertices, dtype=np.float32)
    else:
        pts = np.array(pc_mesh, dtype=np.float32)
    print(f"Loaded point cloud with {len(pts)} points from {path}")
    return pts


def make_gripper_trimesh(scale: float = 1.0) -> trimesh.Trimesh:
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
        cyl(r, midz,     [0,      0, midz / 2]),
        cyl(r, 2*x_off,  [0,      0, midz],     (np.pi/2, [0, 1, 0])),
        cyl(r, finger_h, [ x_off, 0, midz + finger_h / 2]),
        cyl(r, finger_h, [-x_off, 0, midz + finger_h / 2]),
    ]
    return trimesh.util.concatenate(parts)


def main():
    H_grasps = load_grasps(GRASPS_PATH)
    full_pc = load_pointcloud(PC_PATH)
    full_pc -= full_pc.mean(axis=0)

    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)

    # Point cloud
    pc_world = full_pc + OBJECT_POSITION
    colors = np.tile(np.array([[0, 180, 255]], dtype=np.uint8), (len(pc_world), 1))
    server.scene.add_point_cloud("/pointcloud", points=pc_world,
                                 colors=colors, point_size=0.003)

    # Grasps
    gripper_template = make_gripper_trimesh(scale=1.0)
    for i, H in enumerate(H_grasps):
        g = gripper_template.copy()
        g.apply_transform(H)
        g.apply_translation(OBJECT_POSITION)
        t = i / max(len(H_grasps) - 1, 1)
        color = np.array([0, int(255 * t), int(255 * (1 - t))], dtype=np.uint8)
        g.visual = trimesh.visual.ColorVisuals(mesh=g)
        g.visual.vertex_colors = np.tile(
            np.array([*color, 220], dtype=np.uint8), (len(g.vertices), 1)
        )
        server.scene.add_mesh_trimesh(f"/grasps/grasp_{i:03d}", g)

    print(
        f"\nViser running at http://localhost:8080\n"
        f"  Point cloud : {len(full_pc)} points\n"
        f"  Grasps      : {len(H_grasps)}\n"
        "Press Ctrl-C to exit."
    )

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
