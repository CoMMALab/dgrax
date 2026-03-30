"""Gripper visualization utilities for JAX."""
try:
    import open3d as o3d
except ImportError:
    o3d = None
import numpy as np
from pathlib import Path


class GripperGroup:
    """Group of gripper meshes for visualization."""

    def __init__(self, scale=1.0, device="cpu"):
        self.scale = scale
        self.H = None
        self.device = device

    def update_H(self, H):
        self.H = H

    def _get_gripper_mesh(self, panda=False):
        if panda:
            gripper = get_panda_hand_o3d(scale=self.scale)
        else:
            gripper = create_gripper_marker_o3d(scale=self.scale)

        geoms = {
            "gripper": gripper,
        }
        geoms_list = list(geoms.values())
        geom_ = geoms_list[0]
        for val in geoms_list[1:]:
            geom_ += val
        geoms = geom_

        return geoms

    def get_gripper_meshes(self, panda=False):
        assert self.H is not None
        geoms = []
        for H in self.H:
            g = self._get_gripper_mesh(panda=panda)
            g.transform(H)
            geoms.append(g)
        return geoms

    def _get_gripper_swept_volume(self):
        ctrl_pts = get_gripper_control_pts(scale=self.scale)
        width = abs(ctrl_pts[2, 0] - ctrl_pts[3, 0])
        height = abs(0.01) * self.scale
        depth = abs(ctrl_pts[4, 2] - ctrl_pts[2, 2])

        offset = ctrl_pts[1].copy()
        offset[0] = -width / 2
        offset[1] = -height / 2

        grip_plane = o3d.geometry.TriangleMesh.create_box(
            width=width, height=height, depth=depth
        )
        grip_plane.translate(offset, relative=True)
        grip_plane.compute_vertex_normals()
        return grip_plane

    def get_gripper_swept_volumes(self):
        assert self.H is not None
        geoms = []
        for H in self.H:
            g = self._get_gripper_swept_volume()
            g.transform(H)
            geoms.append(g)
        return geoms


def get_gripper_control_pts(scale=1.0):
    midz = 0.0659999996 * scale
    endz = 0.11217 * scale
    x_off = 0.041 * scale
    pts = [
        [0, 0, 0],
        [0, 0, midz],
        [x_off, 0, midz],
        [-x_off, 0, midz],
        [x_off, 0, endz],
        [-x_off, 0, endz],
    ]
    pts = np.array(pts, dtype=np.float32)
    return pts


def create_gripper_marker_o3d(
    color=[0, 0, 255],
    sections=6,
    scale=1.0,
    axes=False,
):
    def create_cylinder(radius, height, resolution, translation):
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=height, resolution=resolution
        )
        cylinder.compute_vertex_normals()
        cylinder.paint_uniform_color(np.array(color) / 255.0)
        cylinder.translate(translation)
        return cylinder

    cfl = create_cylinder(
        0.002 * scale,
        0.11217 * scale - 0.0659999996 * scale,
        sections,
        [0.041 * scale, 0, (0.0659999996 + 0.11217) / 2 * scale],
    )
    cfr = create_cylinder(
        0.002 * scale,
        0.11217 * scale - 0.0659999996 * scale,
        sections,
        [-0.041 * scale, 0, (0.0659999996 + 0.11217) / 2 * scale],
    )
    cb1 = create_cylinder(
        0.002 * scale,
        0.0659999996 * scale,
        sections,
        [0, 0, 0.0659999996 / 2 * scale],
    )
    cb2 = create_cylinder(
        0.002 * scale,
        0.082 * scale,
        sections,
        [0, 0, 0.0659999996 * scale],
    )
    cb2.rotate(
        o3d.geometry.get_rotation_matrix_from_xyz([0, np.pi / 2, 0]), center=[0, 0, 0]
    )
    cb2.translate([0, 0, 0.0659999996 * scale], relative=False)

    gripper = cfl + cfr + cb1 + cb2

    if axes:
        crf = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.02)
        gripper = gripper + crf
    return gripper


def get_panda_hand_o3d(scale=1.0):
    mesh_fp = Path("assets") / "panda_hand_collision.obj"
    assert mesh_fp.exists()
    mesh = o3d.io.read_triangle_mesh(mesh_fp)

    R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, -np.pi / 2))
    mesh.rotate(R, center=(0, 0, 0))

    mesh.scale(scale, center=[0, 0, 0])
    return mesh
