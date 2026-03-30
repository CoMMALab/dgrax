"""Validate grasps script for JAX."""
import argparse
from pathlib import Path

from lib_data import gripper_mesh_checks as gcheck


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp", type=Path, required=False, help="Path to grasp file")
    parser.add_argument(
        "--dir", type=Path, required=False, help="Directory containing grasp files"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no visualization)",
    )
    args = parser.parse_args()

    if args.fp is not None:
        checks = check_file(args.fp)
        print(" Grasp Checks:")
        print(checks)

    if args.dir is not None:
        check_dir(args.dir, n_grasps=10, headless=args.headless, pred_or_gt="gt")
