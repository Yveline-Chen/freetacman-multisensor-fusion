#!/usr/bin/env python3
"""Train the declared methods using real feature caches and one frozen split."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freetacman_fusion.models import ALL_METHODS, MAIN_METHODS, ABLATION_METHODS
from freetacman_fusion.training import DEFAULT_AUGMENTATIONS, TrainingConfig, train_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/features")
    parser.add_argument("--output", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--clean-probability", type=float, default=0.5)
    parser.add_argument("--modality-dropout", type=float, default=0.3)
    parser.add_argument("--augmentations", nargs="*", default=list(DEFAULT_AUGMENTATIONS))
    parser.add_argument("--embrace-mc-samples", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    groups = {"all": ALL_METHODS, "main": MAIN_METHODS, "ablations": ABLATION_METHODS}
    methods = list(dict.fromkeys(method for name in args.methods for method in groups.get(name, (name,))))
    config = TrainingConfig(learning_rate=args.learning_rate, weight_decay=args.weight_decay, batch_size=args.batch_size, max_epochs=args.max_epochs, patience=args.patience, projection_dim=args.projection_dim, hidden_dim=args.hidden_dim, clean_probability=args.clean_probability, modality_dropout=args.modality_dropout, augmentations=tuple(args.augmentations), threads=args.threads, device=args.device, embrace_mc_samples=args.embrace_mc_samples)
    train_all(args.features.resolve(), args.output.resolve(), methods, list(dict.fromkeys(args.seeds)), config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
