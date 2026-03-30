"""Visualization utilities for grasp-diffusion in JAX."""
from pathlib import Path
from typing import Optional
import numpy as np
try:
    import open3d as o3d
    import open3d.visualization as vis
    OPEN3D_AVAILABLE = True
    OPEN3D_RENDERING_AVAILABLE = hasattr(o3d.visualization, 'rendering')
except ImportError:
    o3d = None
    vis = None
    OPEN3D_AVAILABLE = False
    OPEN3D_RENDERING_AVAILABLE = False


def mesh_obj_colorize_o3d_(scene_mesh, colors=(128, 0, 128)):
    if not OPEN3D_AVAILABLE:
        return
    try:
        if not isinstance(colors, np.ndarray):
            colors = np.array(colors, dtype=np.float32)
        colors = colors / 255.0
        scene_mesh.paint_uniform_color(colors)
        scene_mesh.compute_vertex_normals()

    except Exception as e:
        print(f"Error in setting mesh color: {e}")


def pc_to_o3d(pc):
    if not OPEN3D_AVAILABLE:
        raise ImportError("open3d is not installed")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)

    z = pc[:, 2].reshape(-1, 1).copy()
    z = (z - z.min()) / (z.max() - z.min())
    colors = (1 - z) * np.array([255, 0, 0])[None, :] + z * np.array([0, 0, 255])[
        None, :
    ]
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)

    return pcd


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
    if not OPEN3D_AVAILABLE:
        raise ImportError("open3d is not installed")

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
    if not OPEN3D_AVAILABLE:
        raise ImportError("open3d is not installed")
    mesh_fp = Path("assets") / "panda_hand_collision.obj"
    assert mesh_fp.exists()
    mesh = o3d.io.read_triangle_mesh(mesh_fp)

    R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, -np.pi / 2))
    mesh.rotate(R, center=(0, 0, 0))

    mesh.scale(scale, center=[0, 0, 0])
    return mesh


def get_scene_geoms_o3d(
    pc_surf: Optional[np.ndarray] = None,
    mesh_obj = None,
    pc_surf_mean: Optional[np.ndarray] = None,
    rand_H: Optional[np.ndarray] = None,
    H_grasps_gt: Optional[np.ndarray] = None,
    H_grasps_pred: Optional[np.ndarray] = None,
    H_grasps_pred_colors: Optional[list] = None,
    H_grasps_pred_traj: Optional[np.ndarray] = None,
    dataset_scale: float = 1.0,
    gripper_scale: float = 1.0,
):
    if not OPEN3D_AVAILABLE:
        return []
    
    if pc_surf is not None:
        pc_surf = pc_to_o3d(pc_surf)

    if mesh_obj is not None:
        mesh_obj.scale(dataset_scale, center=[0, 0, 0])
        mesh_obj.translate(-pc_surf_mean, relative=True)
        if rand_H is not None:
            mesh_obj.transform(rand_H)
        mesh_obj.translate(pc_surf_mean, relative=True)
        mesh_obj.scale(1 / dataset_scale, center=[0, 0, 0])

        mesh_obj_colorize_o3d_(mesh_obj)

    grasp_gt_list = []
    if H_grasps_gt is not None:
        for i in range(H_grasps_gt.shape[0]):
            _grasp_gt = create_gripper_marker_o3d(
                scale=gripper_scale, color=[0, 255, 0]
            )
            _grasp_gt.transform(H_grasps_gt[i])
            grasp_gt_list.append({f"grasp-gt-{i}": _grasp_gt})

    grasp_pred_list = []
    if H_grasps_pred is not None:
        if H_grasps_pred_colors is None:
            H_grasps_pred_colors = [[0, 0, 255]] * H_grasps_pred.shape[0]
        else:
            assert len(H_grasps_pred_colors) == H_grasps_pred.shape[0]
        for i in range(H_grasps_pred.shape[0]):
            _color = H_grasps_pred_colors[i]
            _grasp_pred = create_gripper_marker_o3d(
                scale=gripper_scale, color=_color
            )

            _grasp_pred.transform(H_grasps_pred[i])
            grasp_pred_list.append({f"grasp-pred-{i}": _grasp_pred})

    grasp_pred_traj_list = []
    if H_grasps_pred_traj is not None:
        z = np.linspace(0, 1, H_grasps_pred_traj.shape[0])[:, None].astype(np.float32)
        colors = (1 - z) * np.array([1.0, 0.0, 0.0])[None, :] + z * np.array(
            [0.0, 0.0, 1.0]
        )[None, :]
        colors = colors.astype(np.float32)

        for t in range(H_grasps_pred_traj.shape[0]):
            H_grasps_pred_i = H_grasps_pred_traj[t]
            for i in range(H_grasps_pred_i.shape[0]):
                _c = colors[t] * 255
                if t == H_grasps_pred_traj.shape[0] - 1:
                    _c = [0.0, 255.0, 0.0]
                _grasp_pred_traj = create_gripper_marker_o3d(
                    scale=gripper_scale,
                    color=_c,
                )
                _grasp_pred_traj.transform(H_grasps_pred_i[i])
                grasp_pred_traj_list.append({f"grasp-pred-traj-{i}": _grasp_pred_traj})

    scene_geoms = [
        *grasp_gt_list,
        *grasp_pred_list,
        *grasp_pred_traj_list,
    ]
    if mesh_obj is not None:
        scene_geoms.append({"object": mesh_obj})
    if pc_surf is not None:
        scene_geoms.append({"pc": pc_surf})
    return scene_geoms


def render_write_o3d(geoms, out_path):
    if not OPEN3D_AVAILABLE or not OPEN3D_RENDERING_AVAILABLE:
        print(f"Warning: open3d rendering not available, skipping render to {out_path}")
        return
    
    h, w = 800, 800
    render = o3d.visualization.rendering.OffscreenRenderer(width=w, height=h)

    mtrl = vis.rendering.MaterialRecord()
    mtrl.shader = "defaultLitTransparency"
    mtrl.base_roughness = 0.01
    mtrl.base_reflectance = 0.25
    mtrl.thickness = 1.0
    mtrl.transmission = 0.25

    for idx, geom in enumerate(geoms):
        for k, v in geom.items():
            render.scene.add_geometry(k, v, mtrl)
    render.scene.set_background([0.8, 0.8, 0.8, 1.0])

    center = None
    half = None
    for g in geoms:
        for k, v in g.items():
            if k == "object":
                center = np.array(v.get_center(), dtype=np.float32)
                ext = np.array(v.get_max_bound(), dtype=np.float32) - np.array(
                    v.get_min_bound(), dtype=np.float32
                )
                half = ext / 2
    half = half * 2

    for geom in geoms:
        for k, v in geom.items():
            geom_tf = render.scene.get_geometry_transform(k)
            geom_tf[:3, -1] -= center
            render.scene.set_geometry_transform(k, geom_tf)
    center = np.array([0, 0, 0], dtype=np.float32)

    low = min(center - half)
    high = max(center + half)
    aspect = h / w

    render.scene.camera.set_projection(
        vis.rendering.Camera.Projection.Ortho,
        low,
        high,
        low * aspect,
        high * aspect,
        0.001,
        50,
    )

    half *= 1.5
    half[0] *= 0.5
    half[1] *= -0.5

    render.scene.camera.look_at(
        center,
        center + half,
        [0, 0, 1],
    )

    img = render.render_to_image()
    o3d.io.write_image(str(out_path), img)
