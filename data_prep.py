"""Data preparation script for grasp-diffusion in JAX."""
import argparse
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np

from rich import print

from lib_data import dataset_acronym as ds_acr
from data_curate import CLASS_TYPES


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to data")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=CLASS_TYPES,
        help="List of object classes to include in the split.",
    )
    parser.add_argument("--npts", type=int, default=10000, help="num of pts to sample")
    args = parser.parse_args()

    data_dir = args.data_dir
    classes = args.classes

    def process_grasp_file(grasp_file):
        grasp_obj = ds_acr.AcronymGrasps(grasp_file, data_dir=data_dir)
        grasp_obj.write_mesh_sampled_pc(n_points=10000)
        grasp_obj.write_sdf_npy_from_json_file()
        print(f"+ Done: {grasp_obj.mesh_fname}")

    grasp_files = ds_acr.get_grasp_files(
        data_dir=data_dir, class_types=classes, filter_good_grasps=True
    )
    print("Total grasp files:", len(grasp_files))

    n_cpus = cpu_count()
    print(f"CPU count: {n_cpus}")
    pool = Pool(processes=(n_cpus - 1))

    for idx, grasp_file in enumerate(grasp_files):
        pool.apply_async(process_grasp_file, args=(grasp_file,))

    pool.close()
    pool.join()

    print("Done")
