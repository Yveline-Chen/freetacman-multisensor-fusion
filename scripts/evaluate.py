#!/usr/bin/env python3
"""Evaluate selected checkpoints on untouched test data and all robust conditions."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freetacman_fusion.models import ALL_METHODS, MAIN_METHODS, ABLATION_METHODS
from freetacman_fusion.evaluation import evaluate_all, evaluation_conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/features")
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embrace-mc-samples", type=int, default=1)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--list-conditions", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()
    if args.list_conditions:
        for condition in evaluation_conditions():
            print(condition.name)
        return
    groups = {"all": ALL_METHODS, "main": MAIN_METHODS, "ablations": ABLATION_METHODS}
    methods = list(dict.fromkeys(method for name in args.methods for method in groups.get(name, (name,))))
    evaluate_all(args.features.resolve(), args.runs.resolve(), args.output.resolve(), methods, list(dict.fromkeys(args.seeds)), batch_size=args.batch_size, device=args.device, threads=args.threads, embrace_mc_samples=args.embrace_mc_samples, selected_conditions=args.conditions, benchmark=not args.no_benchmark)


if __name__ == "__main__":
    main()
