"""Data curation script for grasp-diffusion in JAX."""
import argparse
import math
import random
from pathlib import Path
import json
import glob
import os

from rich import print

from lib_data import dataset_acronym as ds
from lib_data import common as cmn


CLASS_TYPES = [
    "Book",
    "Bottle",
    "Bowl",
    "Cap",
    "CellPhone",
    "Cup",
    "Hammer",
    "Mug",
    "Scissors",
    "Shampoo",
]


def curate(class_types, test=False):
    grasp_files = ds.get_grasp_files("data-dir", class_types)

    info = dict()
    obj_cat_ids = dict()
    for fp in grasp_files:
        fname = Path(fp).name
        obj_cat, obj_id, *_ = fname.split("_")

        if obj_cat not in obj_cat_ids:
            obj_cat_ids[obj_cat] = dict()
            info[obj_cat] = {"instances": 0, "files": 0}

        if obj_id not in obj_cat_ids[obj_cat]:
            obj_cat_ids[obj_cat][obj_id] = []
            info[obj_cat]["instances"] += 1

        obj_cat_ids[obj_cat][obj_id].append(fname)
        info[obj_cat]["files"] += 1

    dataset_full = {
        "objects": obj_cat_ids,
        "info": info,
    }

    info_str = "-test" if test else ""
    save_fp = Path("data-splits") / f"curated{info_str}.yml"
    cmn.write_yaml_file(dataset_full, save_fp)
    print(f"[green]+ Curated: {save_fp}[/green]")


def split(prop):
    curated = cmn.parse_yaml_file(Path("data-splits") / "curated.yml")
    objects = curated["objects"]
    info = curated["info"]

    split_data = {"train": {}, "val": {}}
    split_info = {
        "train": dict(),
        "val": dict(),
    }

    for obj_cat, obj_data in objects.items():
        split_data["train"][obj_cat] = dict()
        split_data["val"][obj_cat] = dict()

        split_info["train"][obj_cat] = {"instances": 0, "files": 0}
        split_info["val"][obj_cat] = {"instances": 0, "files": 0}

        obj_ids = sorted(obj_data.keys())
        n_ids = len(obj_ids)
        n_val = max(math.floor(n_ids * prop), 1)
        n_train = n_ids - n_val

        random.shuffle(obj_ids)
        ids_train = obj_ids[:n_train]
        ids_val = obj_ids[n_train:]

        for obj_id, files in obj_data.items():

            if obj_id in ids_train:
                split_data["train"][obj_cat][obj_id] = files

                split_info["train"][obj_cat]["instances"] += 1
                split_info["train"][obj_cat]["files"] += len(files)
            elif obj_id in ids_val:
                split_data["val"][obj_cat][obj_id] = files

                split_info["val"][obj_cat]["instances"] += 1
                split_info["val"][obj_cat]["files"] = len(files)

    dataset_split = {
        "objects": split_data,
        "info": split_info,
    }

    save_fp = Path("data-splits") / "splitted.yml"
    cmn.write_yaml_file(dataset_split, save_fp)
    print(f"[green]+ Splitted: {save_fp}[/green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classes",
        nargs="+",
        default=CLASS_TYPES,
        help="List of object classes to include in the split.",
    )
    parser.add_argument(
        "--split",
        type=float,
        default=0.1,
        help="Proportion of data to use for validation split.",
    )
    parser.add_argument(
        "--test", action="store_true", help="Curate test data (without splits)."
    )
    parser.add_argument(
        "--seed", type=int, default=123, help="Seed for python random module."
    )
    args = parser.parse_args()

    curate(args.classes, test=args.test)

    if not args.test:
        random.seed(args.seed)
        split(args.split)
