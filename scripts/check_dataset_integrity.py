#!/usr/bin/env python3
"""Dataset integrity checker for grasp diffusion dataset.

This script validates that all files referenced in split YAMLs exist on disk.
It helps identify missing artifacts before running evaluation.
"""

import argparse
from pathlib import Path
from typing import Dict, Set, Tuple, List
import yaml


def load_split_yaml(split_fp: Path) -> Tuple[Dict, str]:
    """Load split YAML and return objects dict and split type."""
    with open(split_fp, 'r') as f:
        data = yaml.safe_load(f)
    
    if 'objects' in data:
        if 'train' in data['objects']:
            return data['objects']['train'], 'train'
        elif 'val' in data['objects']:
            return data['objects']['val'], 'val'
        else:
            return data['objects'], 'test'
    return {}, 'unknown'


def check_dataset_integrity(
    data_dir: Path,
    split_fp: Path,
    verbose: bool = False,
    quick_check: bool = False
) -> Dict:
    """Check dataset integrity by validating split references against disk.
    
    Args:
        data_dir: Path to dataset root (e.g., data-dir/)
        split_fp: Path to split YAML file
        verbose: Print detailed info about each file
        quick_check: Only check first file per object for speed
        
    Returns:
        Dictionary with check results
    """
    results = {
        'data_dir': str(data_dir),
        'split_file': str(split_fp),
        'split_type': '',
        'total_objects': 0,
        'total_files_expected': 0,
        'files_found': 0,
        'files_missing': 0,
        'missing_files': [],
        'found_files': [],
        'objects_by_category': {},
        'errors': []
    }
    
    try:
        objects, split_type = load_split_yaml(split_fp)
        results['split_type'] = split_type
    except Exception as e:
        results['errors'].append(f"Failed to load split YAML: {e}")
        return results
    
    results['total_objects'] = len(objects)
    
    for obj_cat, obj_data in objects.items():
        results['objects_by_category'][obj_cat] = {
            'objects': len(obj_data),
            'files_expected': 0,
            'files_found': 0,
            'files_missing': 0,
            'missing': [],
            'found': []
        }
        
        for obj_id, file_list in obj_data.items():
            if isinstance(file_list, str):
                file_list = [file_list]
            
            results['objects_by_category'][obj_cat]['files_expected'] += len(file_list)
            results['total_files_expected'] += len(file_list)
            
            for filename in file_list:
                expected_path = data_dir / obj_cat / filename
                
                if expected_path.exists():
                    results['found_files'].append(str(expected_path))
                    results['files_found'] += 1
                    results['objects_by_category'][obj_cat]['files_found'] += 1
                    results['objects_by_category'][obj_cat]['found'].append(filename)
                    
                    if verbose:
                        print(f"✓ {obj_cat}/{filename}")
                else:
                    results['missing_files'].append(str(expected_path))
                    results['files_missing'] += 1
                    results['objects_by_category'][obj_cat]['files_missing'] += 1
                    results['objects_by_category'][obj_cat]['missing'].append(filename)
                    
                    if verbose:
                        print(f"✗ MISSING: {obj_cat}/{filename}")
                    
                    if quick_check:
                        break
            
            if quick_check:
                break
        
        if quick_check and obj_cat == list(objects.keys())[0]:
            break
    
    return results


def print_results(results: Dict, detailed: bool = False):
    """Print dataset integrity check results."""
    print("\n" + "=" * 70)
    print("DATASET INTEGRITY CHECK")
    print("=" * 70)
    
    print(f"\nData directory: {results['data_dir']}")
    print(f"Split file: {results['split_file']}")
    print(f"Split type: {results['split_type']}")
    
    if results['errors']:
        print("\nERRORS:")
        for err in results['errors']:
            print(f"  ✗ {err}")
        return
    
    print(f"\n--- Summary ---")
    print(f"Total objects: {results['total_objects']}")
    print(f"Files expected: {results['total_files_expected']}")
    print(f"Files found: {results['files_found']}")
    print(f"Files missing: {results['files_missing']}")
    
    if results['total_files_expected'] > 0:
        found_pct = (results['files_found'] / results['total_files_expected']) * 100
        print(f"Coverage: {found_pct:.1f}%")
    
    if results['missing_files']:
        print(f"\n--- Missing Files ({len(results['missing_files'])}) ---")
        for missing in results['missing_files'][:20]:
            print(f"  ✗ {missing}")
        if len(results['missing_files']) > 20:
            print(f"  ... and {len(results['missing_files']) - 20} more")
    else:
        print("\n✓ All files found! Dataset is complete.")
    
    if detailed and results['objects_by_category']:
        print(f"\n--- By Category ---")
        for cat, cat_data in results['objects_by_category'].items():
            status = "✓" if cat_data['files_missing'] == 0 else "✗"
            print(f"{status} {cat}: {cat_data['files_found']}/{cat_data['files_expected']} files "
                  f"({cat_data['objects']} objects)")
            if cat_data['missing']:
                print(f"    Missing: {cat_data['missing'][:5]}")
                if len(cat_data['missing']) > 5:
                    print(f"    ... and {len(cat_data['missing']) - 5} more")
    
    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Check dataset integrity for grasp diffusion"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data-dir"),
        help="Path to dataset root directory"
    )
    parser.add_argument(
        "--split-fp",
        type=Path,
        default=Path("data-splits/curated-test.yml"),
        help="Path to split YAML file"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print詳細信息 about each file"
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Only check first object for quick sanity check"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print detailed breakdown by category"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    
    args = parser.parse_args()
    
    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        return 1
    
    if not args.split_fp.exists():
        print(f"Error: Split file not found: {args.split_fp}")
        return 1
    
    results = check_dataset_integrity(
        data_dir=args.data_dir,
        split_fp=args.split_fp,
        verbose=args.verbose,
        quick_check=args.quick
    )
    
    if args.json:
        import json
        print(json.dumps(results, indent=2, default=str))
    else:
        print_results(results, detailed=args.detailed)
    
    return 0 if results['files_missing'] == 0 else 1


if __name__ == "__main__":
    exit(main())
