"""Held-out, family-balanced robustness evaluation with per-sample evidence."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .models import SUPPORTED_METHODS, MODALITY_NAMES, LateFusionClassifier, parameter_counts
from .training import LABEL_NAMES, classification_metrics, file_sha256, load_cache, load_checkpoint, predict, require_same_samples, seed_everything, write_json


ROBUST_FAMILIES = ("missing", "noise", "occlusion")


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    cache: str = "clean"
    subset: tuple[int, ...] = (0, 1, 2)
    temporal_mode: str | None = None
    shift: int = 0
    severity: float | None = None
    affected_modality: str | None = None
    reference: str = "clean"


def shift_name(shift: int) -> str:
    return f"m{-shift}" if shift < 0 else (f"p{shift}" if shift > 0 else "zero")


def evaluation_conditions() -> list[Condition]:
    conditions = [Condition("clean", "clean")]
    for name, subset in (("v", (0,)), ("t", (1,)), ("s", (2,)), ("vt", (0, 1)), ("vs", (0, 2)), ("ts", (1, 2)), ("vts", (0, 1, 2))):
        conditions.append(Condition(f"missing_{name}", "missing", subset=subset))
    for modality in ("v", "t"):
        for suffix, sigma in (("002", 0.02), ("005", 0.05), ("010", 0.10)):
            name = f"{modality}_noise_{suffix}"
            conditions.append(Condition(name, "noise", cache=name, severity=sigma, affected_modality=modality))
        for suffix, area in (("010", 0.10), ("030", 0.30), ("050", 0.50)):
            name = f"{modality}_occ_{suffix}"
            conditions.append(Condition(name, "occlusion", cache=name, severity=area, affected_modality=modality))
    for mode, family, subset in (("tactile", "temporal_mismatch", (0, 1, 2)), ("common", "temporal_common_control", (0, 1, 2)), ("t_only", "temporal_t_only_control", (1,))):
        for shift in (-2, -1, 0, 1, 2):
            conditions.append(Condition(f"{family}_{shift_name(shift)}", family, subset=subset, temporal_mode=mode, shift=shift, reference=f"{family}_zero"))
    conditions.extend((Condition("combined_v_occ030_s_missing", "combined", cache="v_occ_030", subset=(0, 1), severity=0.30, affected_modality="v"), Condition("combined_v_missing_t_noise005", "combined", cache="t_noise_005", subset=(1, 2), severity=0.05, affected_modality="t")))
    return conditions


def condition_time_indices(steps: int, condition: Condition) -> dict[str, np.ndarray]:
    if condition.temporal_mode is None:
        return {key: np.arange(steps) for key in MODALITY_NAMES}
    if steps != 16:
        raise ValueError("Temporal protocol requires 16 cached positions and the fixed 2..13 evaluation window")
    base = np.arange(2, 14)
    indices = {key: base.copy() for key in MODALITY_NAMES}
    shifted = MODALITY_NAMES if condition.temporal_mode == "common" else ("t",)
    for key in shifted:
        indices[key] = indices[key] + condition.shift
    return indices


def apply_condition(arrays: dict[str, np.ndarray], condition: Condition) -> dict[str, np.ndarray]:
    time_indices = condition_time_indices(arrays["available"].shape[1], condition)
    changed = {key: arrays[key][:, time_indices[key], :].copy() for key in MODALITY_NAMES}
    changed["quality"] = np.stack([arrays["quality"][:, time_indices[key], index, :] for index, key in enumerate(MODALITY_NAMES)], axis=2)
    changed["available"] = np.stack([arrays["available"][:, time_indices[key], index] for index, key in enumerate(MODALITY_NAMES)], axis=2).astype(bool)
    for index in set(range(3)).difference(condition.subset):
        changed["available"][..., index] = False
        changed[MODALITY_NAMES[index]][...] = 0.0
        changed["quality"][..., index, :] = 0.0
    changed.update({key: arrays[key] for key in ("labels", "ids", "split")})
    return changed


def subset_rows(arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[indices] for key, value in arrays.items()}


def mean_std(values: list[float | None]) -> dict[str, float | int | None]:
    usable = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(usable):
        return {"mean": None, "sample_std": None, "n": 0}
    return {"mean": float(usable.mean()), "sample_std": float(usable.std(ddof=1)) if len(usable) > 1 else None, "n": len(usable)}


def balanced_robustness(records: list[dict[str, Any]]) -> dict[str, Any]:
    families = {}
    complete = True
    available_means = []
    for family in ROBUST_FAMILIES:
        selected = [row for row in records if row["family"] == family and row["condition"] != "missing_vts"]
        usable = [row["macro_f1"] for row in selected if row["macro_f1"] is not None and row["n_valid"] == row["n_total"]]
        mean = float(np.mean(usable)) if usable else None
        families[family] = {"macro_f1": mean, "n_conditions": len(selected), "n_valid_conditions": len(usable)}
        expected_count = {"missing": 6, "noise": 6, "occlusion": 6}[family]
        complete = complete and len(selected) == expected_count and len(usable) == len(selected)
        if mean is not None:
            available_means.append(mean)
    balanced = float(np.mean(available_means)) if len(available_means) == len(ROBUST_FAMILIES) else None
    non_temporal = [row for row in records if row["family"] in (*ROBUST_FAMILIES, "combined") and row["condition"] != "missing_vts" and row["macro_f1"] is not None]
    worst = min(non_temporal, key=lambda row: row["macro_f1"]) if non_temporal else None
    return {"families": families, "balanced_robustness_macro_f1": balanced if complete else None, "balanced_available_conditions_macro_f1": balanced, "complete_comparable_coverage": complete, "definition": "Mean within each of the six nonfull missing subsets, six noise cases and six occlusion cases, then equal mean of the three families. Clean/full-VTS, temporal and combined conditions are excluded. Full score is N/A when any family condition is unavailable; partial coverage is separately named.", "worst_non_temporal_condition": {"name": worst["condition"], "macro_f1": worst["macro_f1"]} if worst else None}


def summarize_weights(weights: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> dict[str, Any] | None:
    usable = valid & np.isfinite(weights).all(axis=(1, 2))
    if not usable.any():
        return None
    return {"modality_order": list(MODALITY_NAMES), "mean": weights[usable].mean(axis=(0, 1)).tolist(), "per_class_mean": {name: weights[usable & (labels == index)].mean(axis=(0, 1)).tolist() if np.any(usable & (labels == index)) else None for index, name in enumerate(LABEL_NAMES)}}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark_model(model, standardizer, arrays, *, batch_size: int = 32, device: str = "cpu", warmup: int = 5, repeats: int = 20) -> dict[str, Any]:
    target = torch.device(device)
    indices = np.arange(min(batch_size, len(arrays["labels"])))
    if not len(indices):
        raise ValueError("Cannot benchmark an empty held-out split")
    batch = {key: torch.from_numpy(value).to(target) for key, value in standardizer.transform(arrays, indices).items()}
    model.eval()
    for _ in range(warmup):
        model(batch)
    synchronize(target)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(batch)
        synchronize(target)
        durations.append(time.perf_counter() - start)
    if isinstance(model, LateFusionClassifier):
        branches = [model.branches[key](batch) for key in MODALITY_NAMES]
        probabilities = torch.stack([torch.softmax(output["logits"], dim=-1) for output in branches], dim=-1)
        available = torch.stack([output["valid"] for output in branches], dim=-1).float()
        weights = available / available.sum(dim=-1, keepdim=True).clamp_min(1)
        def fusion_call():
            return (probabilities * weights[:, None, :]).sum(dim=-1)
        fusion_scope = "Class-probability averaging only; branch classifiers excluded"
    else:
        stacked, quality, available = model.encode_inputs(batch)
        def fusion_call():
            return model.fuse_embeddings(stacked, quality, available)
        fusion_scope = "Fusion over already projected per-time embeddings and observed quality; projection and GRU excluded"
    for _ in range(warmup):
        fusion_call()
    synchronize(target)
    fusion_durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fusion_call()
        synchronize(target)
        fusion_durations.append(time.perf_counter() - start)
    return {"device": str(target), "threads": torch.get_num_threads(), "batch_size": len(indices), "sequence_length": arrays["available"].shape[1], "warmup_iterations": warmup, "timed_iterations": repeats, "cached_classifier_batch_ms_median": float(np.median(durations) * 1000), "cached_classifier_per_demo_ms_median": float(np.median(durations) * 1000 / len(indices)), "isolated_fusion_batch_ms_median": float(np.median(fusion_durations) * 1000), "isolated_fusion_per_demo_ms_median": float(np.median(fusion_durations) * 1000 / len(indices)), "cached_scope": "Input tensors already normalized and on device; ResNet, image decoding, loading, normalization and host-device transfer excluded", "fusion_scope": fusion_scope, "parameter_counts": parameter_counts(model), "frozen_image_encoder_included_in_parameter_counts": False}


def aggregate_results(records: list[dict[str, Any]], run_summaries: dict[tuple[str, int], dict[str, Any]], methods: list[str], seeds: list[int]) -> dict[str, Any]:
    by_method = {}
    conditions = list(dict.fromkeys(row["condition"] for row in records))
    for method in methods:
        rows = [row for row in records if row["method"] == method]
        condition_summary = {}
        for name in conditions:
            selected = [row for row in rows if row["condition"] == name]
            condition_summary[name] = {"family": selected[0]["family"] if selected else None, "macro_f1": mean_std([row["macro_f1"] for row in selected]), "accuracy": mean_std([row["accuracy"] for row in selected]), "valid_samples_per_seed": {str(row["seed"]): row["n_valid"] for row in selected}, "missing_seeds": sorted(set(seeds).difference(row["seed"] for row in selected))}
        robustness_by_seed = {str(seed): balanced_robustness([row for row in rows if row["seed"] == seed]) for seed in seeds}
        by_method[method] = {"conditions": condition_summary, "robustness_by_seed": robustness_by_seed, "balanced_robustness_macro_f1": mean_std([value["balanced_robustness_macro_f1"] for value in robustness_by_seed.values()]), "balanced_available_conditions_macro_f1": mean_std([value["balanced_available_conditions_macro_f1"] for value in robustness_by_seed.values()]), "training_seconds": mean_std([run_summaries[(method, seed)]["training_seconds"] for seed in seeds if (method, seed) in run_summaries])}
    return {"label_order": list(LABEL_NAMES), "seeds": seeds, "standard_deviation": "sample standard deviation (ddof=1), N/A for a single seed", "main_methods": [method for method in methods if method in ("v", "t", "s", "late", "concat", "embrace", "gated")], "methods": by_method, "temporal_reference": "All temporal conditions use the common 12-step base window 2..13; compare only with the corresponding zero-shift control", "not_applicable": "When a method has no surviving input, no prediction is scored; those conditions are N/A, not zero accuracy"}


def evaluate_all(features_root: Path, runs_root: Path, output_root: Path, methods: list[str], seeds: list[int], *, batch_size: int = 32, device: str = "cpu", threads: int = 3, embrace_mc_samples: int = 1, selected_conditions: list[str] | None = None, benchmark: bool = True) -> dict[str, Any]:
    if min(batch_size, threads, embrace_mc_samples) < 1:
        raise ValueError("Batch size, threads and Monte Carlo samples must be positive")
    if any(method not in SUPPORTED_METHODS for method in methods):
        raise ValueError("Unknown evaluation method")
    seed_everything(42, threads)
    clean_path = features_root / "clean.npz"
    clean = load_cache(clean_path)
    clean_hash = file_sha256(clean_path)
    test_indices = np.flatnonzero(clean["split"].astype(str) == "test")
    if not len(test_indices):
        raise ValueError("An untouched test split is required for reported evaluation")
    conditions = evaluation_conditions()
    if selected_conditions is not None:
        known = {condition.name for condition in conditions}
        if not set(selected_conditions).issubset(known):
            raise ValueError(f"Unknown conditions: {sorted(set(selected_conditions).difference(known))}")
        conditions = [condition for condition in conditions if condition.name in selected_conditions]
    required_cache_names = set(condition.cache for condition in conditions)
    missing_caches = [str(features_root / f"{name}.npz") for name in required_cache_names if not (features_root / f"{name}.npz").is_file()]
    if missing_caches:
        raise FileNotFoundError(f"Pixel corruptions must be encoded before evaluation: {missing_caches}")
    loaded = []
    run_summaries = {}
    for method in methods:
        for seed in seeds:
            directory = runs_root / method / f"seed_{seed}"
            model, standardizer, checkpoint = load_checkpoint(directory / "best.pt", device=device)
            if checkpoint["metadata"]["input_fingerprint"]["cache_sha256"]["clean"] != clean_hash:
                raise ValueError(f"Current clean cache differs from training input for {method}, seed {seed}")
            if model.method != method or checkpoint["metadata"]["seed"] != seed:
                raise ValueError(f"Checkpoint identity mismatch: {directory}")
            current_splits = {split: clean["ids"][clean["split"].astype(str) == split].astype(str).tolist() for split in ("train", "val", "test")}
            if checkpoint["metadata"]["input_fingerprint"]["split_ids"] != current_splits or standardizer.train_ids != current_splits["train"]:
                raise ValueError(f"Checkpoint split/normalizer IDs do not match every current sample: {directory}")
            loaded.append((method, seed, model, standardizer, file_sha256(directory / "best.pt")))
            run_summaries[(method, seed)] = json.loads((directory / "run.json").read_text())
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {"conditions": [asdict(condition) for condition in conditions], "methods": methods, "seeds": seeds, "test_ids": clean["ids"][test_indices].astype(str).tolist(), "clean_cache_sha256": clean_hash, "cache_sha256": {}, "checkpoint_sha256": {f"{method}/seed_{seed}": digest for method, seed, _, _, digest in loaded}, "device": device, "threads": threads, "batch_size": batch_size, "embrace_sampling": {"module": "unmodified idearibosome/embracenet @ c61b63dadc6fc8d719bb77475f4734f62697144e", "protocol": "Reset RNG to training_seed+100000 for each condition; fixed test row order and fixed batch size. MC repeat r uses +1009*r. Different batch sizes are distinct sampling protocols.", "mc_samples": embrace_mc_samples}, "training_or_selection_on_test": False}
    write_json(output_root / "evaluation_manifest.json", manifest)
    records = []
    previous_cache_name = None
    current_cache = None
    for condition in conditions:
        if condition.cache != previous_cache_name:
            current_cache = clean if condition.cache == "clean" else load_cache(features_root / f"{condition.cache}.npz")
            require_same_samples(clean, current_cache, condition.cache)
            previous_cache_name = condition.cache
            manifest["cache_sha256"][condition.cache] = file_sha256(features_root / f"{condition.cache}.npz")
        held_out = subset_rows(current_cache, test_indices)
        transformed = apply_condition(held_out, condition)
        indices = np.arange(len(test_indices))
        for method, seed, model, standardizer, checkpoint_hash in loaded:
            predictions = predict(model, standardizer, transformed, indices, batch_size=batch_size, device=device, sampling_seed=seed + 100000, embrace_mc_samples=embrace_mc_samples)
            metrics = classification_metrics(transformed["labels"], predictions["probabilities"], predictions["valid"])
            details = {**metrics, "method": method, "seed": seed, "condition": condition.name, "family": condition.family, "condition_definition": asdict(condition), "checkpoint_sha256": checkpoint_hash, "weight_kind": model.weight_kind, "weight_summary": summarize_weights(predictions["weights"], transformed["labels"], predictions["valid"])}
            directory = output_root / method / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / f"{condition.name}.json", details)
            timing = condition_time_indices(clean["available"].shape[1], condition)
            if method == "v_first_frame":
                timing = {key: value[:1] for key, value in timing.items()}
            np.savez_compressed(directory / f"{condition.name}.npz", ids=transformed["ids"], labels=transformed["labels"], quality=transformed["quality"], weight_kind=np.asarray(model.weight_kind), **predictions, **{f"original_sample_indices_{key}": value for key, value in timing.items()})
            records.append({"method": method, "seed": seed, "condition": condition.name, "family": condition.family, "reference": condition.reference, "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"], "n_total": metrics["n_total"], "n_valid": metrics["n_valid"], "status": metrics["status"]})
        print(f"Evaluated {condition.name}: {len(loaded)} selected checkpoints, {len(test_indices)} test demonstrations", flush=True)
    lookup = {(row["method"], row["seed"], row["condition"]): row for row in records}
    for row in records:
        reference = lookup.get((row["method"], row["seed"], row["reference"]))
        row["macro_f1_delta_from_reference"] = row["macro_f1"] - reference["macro_f1"] if reference and row["macro_f1"] is not None and reference["macro_f1"] is not None else None
    if records:
        with (output_root / "conditions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    aggregate = aggregate_results(records, run_summaries, methods, seeds)
    aggregate["complete_planned_condition_set"] = selected_conditions is None
    write_json(output_root / "aggregate.json", aggregate)
    write_json(output_root / "evaluation_manifest.json", manifest)
    if benchmark:
        clean_test = subset_rows(clean, test_indices)
        measurements = {}
        for method, seed, model, standardizer, _ in loaded:
            if seed == seeds[0]:
                measurements[method] = benchmark_model(model, standardizer, clean_test, batch_size=batch_size, device=device)
        write_json(output_root / "cached_efficiency.json", {"measurements": measurements, "checkpoint_seed": seeds[0], "complete_image_encoding_latency": "Measured separately by the image pipeline; cached latency must not be reported as end-to-end latency"})
    return aggregate
