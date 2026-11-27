#!/usr/bin/env python3
"""Run a real-data frozen-feature demo or encode a prepared sensor sample."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freetacman_fusion.training import LABEL_NAMES, load_cache, load_checkpoint, predict, seed_everything
from freetacman_fusion.evaluation import Condition, apply_condition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "demo/gated_seed42.pt")
    parser.add_argument("--features", type=Path, default=ROOT / "demo/clean.npz")
    parser.add_argument("--sample", type=Path, help="Prepared real sample NPZ; enables image encoding instead of cached demo")
    parser.add_argument("--id", help="Exact demonstration ID in the feature demo")
    parser.add_argument("--modalities", choices=("vts", "vt", "vs", "ts", "v", "t", "s"), default="vts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seed_everything(42, 2)
    model, standardizer, checkpoint = load_checkpoint(args.checkpoint)
    if args.sample:
        from freetacman_fusion.features import FrozenEncoder
        from freetacman_fusion.inference import encode_sample, load_sample
        frames, state = load_sample(args.sample)
        arrays = encode_sample(frames, state, FrozenEncoder(threads=2), sample_id=args.sample.stem)
        index = 0
        true_label = None
    else:
        arrays = load_cache(args.features)
        matches = np.flatnonzero(arrays["ids"] == args.id) if args.id else np.arange(len(arrays["ids"]))
        if not len(matches):
            raise SystemExit(f"Unknown demonstration ID {args.id!r}. Available: {arrays['ids'].tolist()}")
        index = int(matches[0])
        true_label = LABEL_NAMES[int(arrays["labels"][index])]
    modalities = tuple(i for i, key in enumerate(("v", "t", "s")) if key in args.modalities)
    transformed = apply_condition(arrays, Condition("demo", "demo", subset=modalities))
    output = predict(model, standardizer, transformed, np.asarray([index]), batch_size=1, sampling_seed=100042)
    valid = bool(output["valid"][0])
    probabilities = output["probabilities"][0]
    weights = output["weights"][0]
    result = {"demonstration": str(arrays["ids"][index]), "source": "prepared sensor frames" if args.sample else "bundled real held-out feature cache", "method": model.method, "seed": checkpoint["metadata"]["seed"], "available_modalities": args.modalities.upper(), "status": "ok" if valid else "not_applicable", "true_class": true_label, "predicted_class": LABEL_NAMES[int(probabilities.argmax())] if valid else None, "probabilities": {name: float(value) for name, value in zip(LABEL_NAMES, probabilities)} if valid else None, "weight_kind": model.weight_kind, "mean_weights": dict(zip(("V", "T", "S"), weights.mean(axis=0).tolist())) if valid and np.isfinite(weights).all() else None, "per_time_weights": weights.tolist() if valid and np.isfinite(weights).all() else None}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
