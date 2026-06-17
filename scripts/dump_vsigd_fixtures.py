"""Dump per-object conditioning fixtures for the VSIGD backend.

Runs against the *real* VSIGD PyTorch dataset (needs the mesh2sdf-nglod SDF data
referenced by the train config), producing an npz consumable by
scripts/benchmark_quality.py: surface clouds in VSIGD's normalised frame, the
per-object mesh-normalisation params, and ground-truth good grasps.

Run in the PyTorch env from the repo root, e.g.:
    conda run -n grasp-diffusion-pytorch python scripts/dump_vsigd_fixtures.py \
        --vsigd-dir external/vsigd \
        --cfg external/vsigd/runs-dir/train-full/train_full.yml \
        --n-objects 10 --out runs-dir/fixtures/vsigd_full_fixtures.npz

For the partial model add --partial and point --cfg at train_partial.yml.
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vsigd-dir", default="external/vsigd")
    ap.add_argument("--cfg", required=True, help="VSIGD train yml (has data + NetworkSpecs)")
    ap.add_argument("--partial", action="store_true", help="use partial point clouds")
    ap.add_argument("--n-objects", type=int, default=10)
    ap.add_argument("--out", default="runs-dir/fixtures/vsigd_full_fixtures.npz")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.vsigd_dir))
    cwd0 = os.getcwd()
    os.chdir(args.vsigd_dir)  # dataset paths are relative to the vsigd dir

    import yaml
    from lib_data import dataset_acronym

    cfg = yaml.safe_load(open(os.path.relpath(args.cfg, args.vsigd_dir)
                               if os.path.isabs(args.cfg) else
                               os.path.relpath(os.path.abspath(args.cfg), args.vsigd_dir)))
    dcfg = cfg["data"]
    ds = dataset_acronym.PointcloudAcronymAndNglodSDFDataset(
        data_dir=dcfg["data_dir"],
        sdf_data_path=dcfg["sdf_data_subdir"],
        class_type=dcfg["class_type"],
        n_pointcloud=dcfg["pc_points"],
        n_density=dcfg["grasp_density"],
        n_coords=dcfg["sdf_points"],
        augmented_rotation=False,
        partial=args.partial,
    )
    n = min(args.n_objects, len(ds))
    print(f"VSIGD dataset objects: {len(ds)}; dumping {n}")

    keys = ("pc_surf_mean", "mesh_load_scale", "norm_center", "norm_scale", "data_scale")
    cols = {k: [] for k in keys}
    pc_surf, gt_grasps, names = [], [], []
    for i in range(n):
        s = ds[i]
        pc_surf.append(np.asarray(s["pc_surf"], dtype=np.float32))
        gt_grasps.append(np.asarray(s["H_grasps"], dtype=np.float32))
        for k in keys:
            v = s[k]
            cols[k].append(np.asarray(v.cpu() if hasattr(v, "cpu") else v, dtype=np.float32))
        go = ds.get_graspobj_for_object(i)
        names.append(f"{go.mesh_type}_{go.mesh_id}")
        print(f"  [{i}] {names[-1]}: pc{pc_surf[-1].shape} gt{gt_grasps[-1].shape}")

    os.chdir(cwd0)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save = {
        "pc_surf": np.stack(pc_surf),
        "gt_grasps": np.array(gt_grasps, dtype=object),
        "object_names": np.array(names),
    }
    for k in keys:
        save[k] = np.stack(cols[k])
    np.savez(out, **save)
    print(f"Saved {n} objects to {out}")


if __name__ == "__main__":
    main()
