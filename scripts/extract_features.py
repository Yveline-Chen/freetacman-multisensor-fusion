#!/usr/bin/env python3
"""Build real-data frozen ResNet18 feature caches for clean and corrupted streams."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freetacman_fusion.features import CONDITIONS, build_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.json")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/samples")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features")
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    metadata = build_cache(args.manifest, args.samples, args.output, args.conditions, args.image_size, args.threads, args.device, args.batch_size, args.limit)
    print(json.dumps({"samples": metadata["samples"], "conditions": list(metadata["conditions"])}))


if __name__ == "__main__":
    main()
