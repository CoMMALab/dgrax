"""Dump per-object conditioning fixtures for the BASELINE backend (JAX dataset).

Produces an npz consumable by scripts/benchmark_quality.py: surface clouds and
ground-truth good grasps in the baseline's normalised (centred, data_scale'd)
frame. Runnable wherever the baseline data-dir is present.

    python scripts/dump_baseline_fixtures.py --n-objects 10 \
        --out runs-dir/fixtures/baseline_fixtures.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from lib_data.dataset_acronym import AcronymPcSdfDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yml")
    ap.add_argument("--split", default="data-splits/splitted.yml")
    ap.add_argument("--n-objects", type=int, default=10)
    ap.add_argument("--num-grasps", type=int, default=200)
    ap.add_argument("--num-pts", type=int, default=1024)
    ap.add_argument("--out", default="runs-dir/fixtures/baseline_fixtures.npz")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    split = yaml.safe_load(open(args.split))
    if "objects" in split:  # {info, objects: {train, val}}
        split = split["objects"]
    split = split.get("val", split.get("train", split))

    ds = AcronymPcSdfDataset(
        data_dir=cfg["data"]["dataset"]["data_dir"],
        data_split=split,
        num_grasps=args.num_grasps,
        num_pts=args.num_pts,
        num_pts_dist=None,
        data_scale=cfg["data"]["dataset"]["data_scale"],
        aug_rotation=False,
    )
    n = min(args.n_objects, len(ds))
    print(f"Dataset objects: {len(ds)}; dumping {n}")

    pc_surf, gt_grasps, names = [], [], []
    for i in range(n):
        s = ds[i]
        pc_surf.append(np.asarray(s["pc_surf"], dtype=np.float32))
        gt_grasps.append(np.asarray(s["H_grasps"], dtype=np.float32))
        go = ds.get_graspobj_for_object(i)
        names.append(f"{go.mesh_type}_{go.mesh_id}")
        print(f"  [{i}] {names[-1]}: pc{pc_surf[-1].shape} gt{gt_grasps[-1].shape}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(
        args.out,
        pc_surf=np.stack(pc_surf),
        gt_grasps=np.array(gt_grasps, dtype=object),
        object_names=np.array(names),
    )
    print(f"Saved {n} objects to {args.out}")


if __name__ == "__main__":
    main()
