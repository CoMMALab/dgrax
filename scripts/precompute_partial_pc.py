"""Precompute partial point clouds: every view of every split object, rendered once.

Replaces vsigd's per-sample raycasting (lib_data/partial_pc.py camera model, 1000 Fibonacci
views). Per object (grasp file -> mesh at its scale) writes
    <data_dir>/<out_subdir>/<category>/<mesh_stem>_<mesh_scale>.npz
        pts     [views, points, 3] float16  random subset of each view's hits, relative to
                                            `center` (keeps float16 error ~ object size, not
                                            mesh offset), zero-padded where a view has fewer hits
        center  [3] float32                 mesh centroid: mesh-frame point = pts + center
        n_hits  [views] int32               full hit count of each view
The dataset (AcronymPartialPc*) samples a view with n_hits >= num_pts per training sample.
Resumable: existing files are skipped.

    python scripts/precompute_partial_pc.py                     # OptiX (build lib_data/optix_raycast first)
    python scripts/precompute_partial_pc.py --backend cpu       # trimesh/Embree fallback, ~150x slower
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from lib_data import common as cmn
from lib_data import dataset_acronym as ds
from lib_data import partial_pc as P


def split_objects(data_dir, split_fp):
    """[(grasp_fp, AcronymGrasps)] for every grasp file in the split (train + val)."""
    split = cmn.parse_yaml_file(Path(split_fp))
    out = []
    for objs in split["objects"].values():
        for cat, d in objs.items():
            for fnames in d.values():
                for f in fnames:
                    fp = f"{data_dir}/grasps/{cat}/{f}"
                    out.append((fp, ds.AcronymGrasps(fp, data_dir=data_dir)))
    return out


def out_path(root, g):
    mesh_fp = Path(g.mesh_fname)
    return Path(root) / mesh_fp.parent.name / f"{mesh_fp.stem}_{g.mesh_scale}.npz"


def render_object(g, views, backend, seed):
    mesh = g.load_mesh()
    center = mesh.centroid.copy()
    mesh.apply_translation(-center)
    T = P.views_to_tfs(mesh, P.fibonacci_sphere(P.NUM_VIEWS)[:views], rng=np.random.RandomState(seed))
    if backend == "optix":
        from lib_data.optix_raycast import render_partial_pointclouds_gpu
        pcs = render_partial_pointclouds_gpu(mesh, T)
    else:
        pcs = [P.render_partial_pointcloud(mesh, t) for t in T]
    return pcs, center.astype(np.float32)  # pcs relative to the centroid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data-dir")
    ap.add_argument("--split", default="data-splits/splitted.yml")
    ap.add_argument("--out_subdir", default="partial_pc")
    ap.add_argument("--out_dir", default=None, help="override <data_dir>/<out_subdir>")
    ap.add_argument("--views", type=int, default=P.NUM_VIEWS)
    ap.add_argument("--points", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="first N objects only (testing)")
    ap.add_argument("--backend", choices=["optix", "cpu"], default="optix")
    a = ap.parse_args()
    root = Path(a.out_dir or Path(a.data_dir) / a.out_subdir)

    objs = split_objects(a.data_dir, a.split)[: a.limit]
    todo = [(fp, g) for fp, g in objs if not out_path(root, g).exists()]
    print(f"{len(objs)} objects, {len(objs) - len(todo)} already done -> {root}")
    t0 = time.time()
    for i, (fp, g) in enumerate(todo):
        seed = int.from_bytes(hashlib.blake2b(f"{g.mesh_fname}_{g.mesh_scale}".encode(), digest_size=4).digest(), "little")
        pcs, center = render_object(g, a.views, a.backend, seed)
        rng = np.random.default_rng(seed)
        pts = np.zeros((a.views, a.points, 3), np.float16)
        n_hits = np.array([len(pc) for pc in pcs], np.int32)
        for k, pc in enumerate(pcs):
            m = min(len(pc), a.points)
            pts[k, :m] = pc[rng.choice(len(pc), m, replace=False)]
        f = out_path(root, g)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, pts=pts, center=center, n_hits=n_hits)
        tmp.rename(f)  # atomic: an interrupted run never leaves a partial file
        if i % 25 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            print(f"[{i + 1}/{len(todo)}] {f.parent.name}/{f.name}: hits min/median {n_hits.min()}/{int(np.median(n_hits))}, "
                  f"views < {a.points} hits: {(n_hits < a.points).sum()}  ({el / (i + 1):.1f} s/object, "
                  f"ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
