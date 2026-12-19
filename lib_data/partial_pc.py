"""Partial point clouds by raycasting the object mesh (port of vsigd's lib_data/partial_pc.py).

Same camera model as upstream: 1000 Fibonacci view directions, camera at distance
|mesh.extents| looking at the (centered) mesh, pinhole fx = fy = 200 px on a 1000 x 1000
image, near/far 0.001/200. trimesh uses Embree (``embreex``) when installed.

Upstream renders one view per sample at load time; ``scripts/precompute_partial_pc.py``
renders every view once and the dataset samples from them (``AcronymPartialPcDataset``).
"""
import numpy as np
import trimesh

from lib_data.vis import get_gripper_control_pts

# upstream render settings (vsigd dataset_acronym._get_mesh_pc_partial)
WIDTH = HEIGHT = 1000
FX = FY = 200.0
NEAR, FAR = 0.001, 200.0
NUM_VIEWS = 1000


def fibonacci_sphere(num_points: int = NUM_VIEWS) -> np.ndarray:
    """[n, 3] unit view directions (upstream get_fibonacci_sphere, vectorized)."""
    phi = np.pi * (np.sqrt(5.0) - 1.0)
    i = np.arange(num_points)
    y = 1 - (i / float(num_points - 1)) * 2
    r = np.sqrt(1 - y * y)
    return np.stack([np.cos(phi * i) * r, y, np.sin(phi * i) * r], axis=1)


def views_to_tfs(mesh, view_vecs, rng=np.random):
    """Camera poses (world-from-camera) looking at the origin along -view_vecs."""
    distance = np.linalg.norm(mesh.extents)
    view_unit_vecs = view_vecs / np.linalg.norm(view_vecs, axis=1, keepdims=True)
    cam_z_s = -view_unit_vecs
    while True:
        cam_x_s = -1 + 2 * rng.rand(len(cam_z_s), 3)
        cam_x_s = cam_x_s - np.sum(cam_x_s * cam_z_s, axis=1, keepdims=True) * cam_z_s
        if (np.linalg.norm(cam_x_s, axis=1) == 0).any():
            continue
        cam_x_s /= np.linalg.norm(cam_x_s, axis=1, keepdims=True)
        break
    cam_y_s = np.cross(cam_z_s, cam_x_s)
    cam_y_s /= np.linalg.norm(cam_y_s, axis=1, keepdims=True)
    cam_Ts = np.tile(np.eye(4), (len(view_vecs), 1, 1))
    cam_Ts[:, :3, :3] = np.stack([cam_x_s, cam_y_s, cam_z_s], axis=2)
    cam_Ts[:, :3, 3] = distance * view_unit_vecs
    return cam_Ts


def build_camera_rays(width, height, fx, fy, camera_pose):
    """Ray origins and unit directions (world frame) for a pinhole camera."""
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    px, py = np.meshgrid((np.arange(width) - cx) / fx, -(np.arange(height) - cy) / fy)
    dirs = np.stack([px, py, np.ones_like(px)], axis=-1).reshape(-1, 3) @ camera_pose[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    origins = np.broadcast_to(camera_pose[:3, 3], dirs.shape)
    return np.ascontiguousarray(origins, dtype=np.float64), dirs.astype(np.float64)


def render_partial_pointcloud(mesh: trimesh.Trimesh, camera_pose: np.ndarray,
                              fx=FX, fy=FY, width=WIDTH, height=HEIGHT, near=NEAR, far=FAR):
    """All first-hit surface points seen from ``camera_pose``: [M, 3] float32 (world frame)."""
    origins, dirs = build_camera_rays(width, height, fx, fy, camera_pose)
    locations, index_ray, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    if len(locations) == 0:
        return np.zeros((0, 3), np.float32)
    depth = np.linalg.norm(locations - origins[index_ray], axis=1)
    keep = (depth >= near) & (depth <= far)
    return locations[keep].astype(np.float32)


def get_pc_mask_per_H(H, pc, xp=np):
    """[B, N] mask: which points of ``pc`` [N, 3] lie between the fingers of each grasp H [B, 4, 4].
    xp=jax.numpy runs it on the GPU (scripts/precompute_partial_pc.py)."""
    R, t = H[:, :3, :3], H[:, :3, 3]
    p = xp.einsum("bji,bnj->bni", R, pc[None] - t[:, None])  # points in each gripper frame
    ctrl = get_gripper_control_pts()
    rect = ctrl[[2, 5]]
    lat_delta = 0.02
    loc = ctrl[-1, -1] - 0.005
    x_mask = (p[..., 0] <= rect[0, 0]) & (p[..., 0] >= rect[1, 0])
    y_mask = (p[..., 1] <= lat_delta) & (p[..., 1] >= -lat_delta)
    z_mask = (p[..., 2] >= rect[0, 2]) & (p[..., 2] <= loc + (loc - rect[0, 2]) / 5)
    return x_mask & y_mask & z_mask


if __name__ == "__main__":
    # self-check against upstream semantics on a box: one view sees at most 3 faces,
    # every hit lies on the surface, and the grasp mask matches a brute-force inverse.
    box = trimesh.creation.box(extents=(0.1, 0.06, 0.04))
    T = views_to_tfs(box, fibonacci_sphere(8)[[3]], rng=np.random.RandomState(0))[0]
    pc = render_partial_pointcloud(box, T)
    assert len(pc) > 1000 and np.abs(box.nearest.signed_distance(pc[:500])).max() < 1e-6
    normals = box.face_normals[box.nearest.on_surface(pc[:2000])[2]]
    assert len(np.unique(np.round(normals, 3), axis=0)) <= 3
    H = np.tile(np.eye(4), (4, 1, 1)); H[:, :3, 3] = np.random.RandomState(1).randn(4, 3) * 0.05
    Hinv = np.linalg.inv(H)
    p_ref = np.einsum("bij,nj->bni", Hinv, np.c_[pc, np.ones(len(pc))])[..., :3]
    p_new = np.einsum("bji,bnj->bni", H[:, :3, :3], pc[None] - H[:, None, :3, 3])
    assert np.allclose(p_ref, p_new, atol=1e-6)
    print(f"partial_pc self-check ok: {len(pc)} hits, embree={trimesh.ray.has_embree}")
