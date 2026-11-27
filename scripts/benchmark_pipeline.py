#!/usr/bin/env python3
"""Benchmark batch-one inference from sampled frames and cached features."""

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from freetacman_fusion.features import FrozenEncoder
from freetacman_fusion.inference import encode_sample, load_sample
from freetacman_fusion.models import MAIN_METHODS, parameter_counts
from freetacman_fusion.training import load_checkpoint, seed_everything, write_json


def measure(function, warmup, repeats):
    for _ in range(warmup):
        function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)), "repeats": repeats, "warmup": warmup, "measurements_ms": times}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.json")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/samples")
    parser.add_argument("--output", type=Path, default=ROOT / "results/efficiency.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    seed_everything(42, args.threads)
    manifest = json.loads(args.manifest.read_text())
    selected = next(row for row in manifest["demos"] if row["split"] == "test")
    frames, state = load_sample(args.samples / (selected["demo_id"] + ".npz"))
    encoder = FrozenEncoder(threads=args.threads)
    rows = {}
    for method in MAIN_METHODS:
        model, standardizer, checkpoint = load_checkpoint(args.runs / method / "seed_42/best.pt")
        def full_pipeline():
            arrays = encode_sample(frames, state, encoder, sample_id=selected["demo_id"], modalities=model.active)
            batch = {key: torch.from_numpy(value) for key, value in standardizer.transform(arrays, np.asarray([0])).items()}
            return model(batch)
        arrays = encode_sample(frames, state, encoder, sample_id=selected["demo_id"], modalities=model.active)
        batch = {key: torch.from_numpy(value) for key, value in standardizer.transform(arrays, np.asarray([0])).items()}
        counts = parameter_counts(model)
        uses_image = 0 in model.active or 1 in model.active
        rows[method] = {"full_from_sampled_frames": measure(full_pipeline, 3, args.repeats), "cached_tensor_classifier": measure(lambda: model(batch), 5, max(args.repeats, 50)), "trainable_parameters": counts["trainable"], "unique_total_parameters": counts["total"] + (encoder.parameter_count if uses_image else 0), "frozen_encoder_parameters": encoder.parameter_count if uses_image else 0, "active_modalities": model.active, "checkpoint_seed": 42, "embrace_mc_samples": 1 if method == "embrace" else None}
        print(method, rows[method]["full_from_sampled_frames"]["median_ms"], flush=True)
    receipt = {"batch_size": 1, "sequence_length": 16, "image_size": 128, "device": "cpu", "threads": args.threads, "processor": platform.processor(), "demo_id": selected["demo_id"], "sampling_rule": "First test demonstration in the frozen manifest, chosen without looking at predictions", "full_scope": "Preprocessing of decoded 224px sampled RGB frames, pixel-to-feature encoder, observed quality, fitted standardization, fusion and GRU. Video file decoding, temporal sampling, and relative-pose conversion precede this boundary and are excluded.", "cached_scope": "Already normalized CPU tensors, fusion and GRU only", "gpu_peak_memory_mb": None, "gpu_note": "No GPU was available or used", "shared_frozen_encoder_counted_once": True, "measurements": rows}
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
