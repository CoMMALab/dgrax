"""Common utilities for JAX."""
import datetime
from pathlib import Path
from typing import Dict
import yaml


def parse_yaml_file(filepath: Path) -> Dict:
    assert filepath.exists(), f"Non-existent yaml file: {filepath}"
    with open(filepath, "r") as f:
        data = yaml.safe_load(f)
    return data


def write_yaml_file(data: Dict, filepath: Path):
    with open(filepath, "w") as f:
        yaml.dump(data, f, default_flow_style=False)


def print_highlight(txt, starlen=20):
    print("-" * starlen)
    print(f"{txt}")
    print("-" * starlen)


def get_datetime(format=False):
    ymd_hms = datetime.datetime.now()
    if format:
        ymd_hms = f"{ymd_hms:%Y-%m-%d_%H-%M-%S}"
    return ymd_hms
