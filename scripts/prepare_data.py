#!/usr/bin/env python3
"""Freeze a reproducible FreeTacMan cohort and prepare real multimodal samples."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freetacman_fusion import data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "freeze", "download", "prepare", "audit"))
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "manifests")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--prepared-root", type=Path, default=ROOT / "data/samples")
    parser.add_argument("--per-class", type=int, choices=(60, 80), default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--wait-for-downloads", action="store_true")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    inventory_path = args.manifest_dir / "inventory.json"
    split_path = args.manifest_dir / "splits.json"
    if args.command == "inventory":
        inventory = data.make_inventory(args.workers)
        data.write_json(inventory_path, inventory)
        print(inventory["summary"])
        print(f"Repeated source hashes: {len(inventory['repeated_source_hashes'])}")
    elif args.command == "freeze":
        if split_path.exists():
            raise SystemExit(f"Frozen split already exists: {split_path}; preserve its identity.")
        manifest = data.freeze_splits(data.read_json(inventory_path), args.per_class, args.seed)
        data.write_json(split_path, manifest)
        print(f"Frozen {len(manifest['demos'])} demos, {manifest['source_bytes']:,} source bytes, SHA-256 {data.sha256_file(split_path)}")
    elif args.command == "download":
        demos = data.select_demos(data.read_json(split_path), args.pilot)
        report_name = "pilot_downloads.json" if args.pilot else "downloads.json"
        data.download_demos(demos, args.raw_root, args.manifest_dir / report_name, args.workers)
    elif args.command == "prepare":
        demos = data.select_demos(data.read_json(split_path), args.pilot)
        report_name = "pilot_preparation.json" if args.pilot else "preparation.json"
        operation = data.prepare_as_downloads_finish if args.wait_for_downloads else data.prepare_demos
        operation(demos, args.raw_root, args.prepared_root, args.manifest_dir / report_name, min(args.workers, 4), args.image_size)
    else:
        report = data.audit_prepared(data.read_json(split_path), args.prepared_root)
        data.write_json(args.manifest_dir / "audit.json", report)
        print({key: value for key, value in report.items() if key != "recordings"})
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
