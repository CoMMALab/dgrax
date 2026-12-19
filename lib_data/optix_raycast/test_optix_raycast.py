"""GPU raycaster vs the CPU (trimesh/Embree) reference, per pixel.

python -m lib_data.optix_raycast.test_optix_raycast   (needs a built raycaster and a GPU)
Checks on a box and 3 split meshes x 20 views: hit/miss masks agree on >= 99.9% of pixels,
and >= 99.99% of shared hits agree in depth to 1e-4 x camera distance. (Rare outliers are rays
through cracks between triangles; on the Bottle mesh the one outlier was Embree's miss, checked
against trimesh's exact intersector.) Then times a 1000-view object.
"""
import os
import time

import numpy as np
import trimesh

from lib_data import dataset_acronym as ds
from lib_data import partial_pc as P
from lib_data.optix_raycast import render_partial_pointclouds_gpu

MESHES = ["Mug", "Bottle", "Scissors"]  # one object each from the training categories


def cpu_depth(mesh, T):
    """CPU per-pixel depth (NaN = miss), same rays/filter as partial_pc.render_partial_pointcloud."""
    o, d = P.build_camera_rays(P.WIDTH, P.HEIGHT, P.FX, P.FY, T)
    loc, ray, _ = mesh.ray.intersects_location(o, d, multiple_hits=False)
    depth = np.full(len(o), np.nan)
    depth[ray] = np.linalg.norm(loc - o[ray], axis=1)
    depth[(depth < P.NEAR) | (depth > P.FAR)] = np.nan
    return depth


def compare(name, mesh, n_views=20):
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.centroid)
    T = P.views_to_tfs(mesh, P.fibonacci_sphere()[:: P.NUM_VIEWS // n_views][:n_views],
                       rng=np.random.RandomState(0))
    pts, pix = render_partial_pointclouds_gpu(mesh, T, return_pixels=True)
    dist = np.linalg.norm(mesh.extents)
    worst_mask, n_out, n_both = 1.0, 0, 0
    for k in range(n_views):
        ref = cpu_depth(mesh, T[k])
        gpu = np.full_like(ref, np.nan)
        gpu[pix[k]] = np.linalg.norm(pts[k] - T[k][:3, 3], axis=1)
        agree = np.mean(np.isnan(ref) == np.isnan(gpu))
        both = ~np.isnan(ref) & ~np.isnan(gpu)
        err = np.abs(ref[both] - gpu[both]) / dist
        worst_mask = min(worst_mask, agree)
        n_out += int((err > 1e-4).sum()); n_both += int(both.sum())
        assert agree >= 0.999, (name, k, agree)
    assert n_out <= 1e-4 * n_both, (name, n_out, n_both)
    print(f"{name:9s} {n_views} views: mask agreement >= {worst_mask:.6f}, "
          f"depth outliers {n_out}/{n_both} shared pixels")
    return mesh


def split_mesh(cat):
    f = sorted(os.listdir(f"data-dir/grasps/{cat}"))[0]
    return ds.AcronymGrasps(f"data-dir/grasps/{cat}/{f}", data_dir="data-dir").load_mesh()


if __name__ == "__main__":
    compare("box", trimesh.creation.box(extents=(0.1, 0.06, 0.04)))
    meshes = [compare(c, split_mesh(c)) for c in MESHES]

    m = meshes[0]
    T = P.views_to_tfs(m, P.fibonacci_sphere(), rng=np.random.RandomState(0))
    render_partial_pointclouds_gpu(m, T[:10])  # warm up (OptiX module compile)
    t0 = time.perf_counter(); pts = render_partial_pointclouds_gpu(m, T); t_gpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    for k in range(10):
        P.render_partial_pointcloud(m, T[k])
    t_cpu = (time.perf_counter() - t0) / 10
    print(f"timing (Mug, {len(T)} views, ~{int(np.median([len(p) for p in pts]))} hits/view): "
          f"GPU {t_gpu * 1e3:.0f} ms total ({t_gpu / len(T) * 1e3:.2f} ms/view); "
          f"CPU Embree {t_cpu * 1e3:.0f} ms/view -> {t_cpu / (t_gpu / len(T)):.0f}x")
    print("ALL OPTIX RAYCAST CHECKS PASSED")
