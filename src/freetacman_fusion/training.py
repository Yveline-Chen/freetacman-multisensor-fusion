"""Reproducible training and prediction on real, immutable feature caches."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import time
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .models import ALL_METHODS, SUPPORTED_METHODS, INPUT_DIMS, MAIN_METHODS, MODALITY_NAMES, QUALITY_DIM, FusionClassifier, LateFusionClassifier, active_modalities, build_model, parameter_counts


LABEL_NAMES = ("UsbPlug", "PullDrawer", "PourWater", "Stir", "WipeBoard", "Hammer", "Unzip", "SqueezeToothpaste")
DEFAULT_AUGMENTATIONS = ("v_noise_005", "t_noise_005", "v_occ_030", "t_occ_030")
ARRAY_KEYS = (*MODALITY_NAMES, "quality", "available", "labels", "ids", "split")
CHECKPOINT_VERSION = 1


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: Any) -> int:
    value = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63 - 1)


def seed_everything(seed: int, threads: int = 3) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        missing = set(ARRAY_KEYS).difference(archive.files)
        if missing:
            raise ValueError(f"Feature cache {path} is missing {sorted(missing)}")
        arrays = {key: np.asarray(archive[key]) for key in ARRAY_KEYS}
    validate_cache(arrays, str(path))
    return arrays


def validate_cache(arrays: dict[str, np.ndarray], source: str = "cache") -> None:
    labels = arrays["labels"]
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or not len(labels):
        raise ValueError(f"{source}: labels must be a nonempty integer vector")
    if labels.min() < 0 or labels.max() >= len(LABEL_NAMES):
        raise ValueError(f"{source}: labels must follow the fixed eight-class order")
    count = len(labels)
    available = arrays["available"]
    if available.ndim != 3 or available.shape[0] != count or available.shape[2] != 3 or available.shape[1] < 1:
        raise ValueError(f"{source}: available must have shape [N, T, 3]")
    if not np.isin(available, [0, 1]).all():
        raise ValueError(f"{source}: availability values must be binary")
    available = available.astype(bool)
    for index, (key, width) in enumerate(zip(MODALITY_NAMES, INPUT_DIMS)):
        values = arrays[key]
        if values.shape != (*available.shape[:2], width):
            raise ValueError(f"{source}: {key} shape is {values.shape}, expected {(*available.shape[:2], width)}")
        if not np.isfinite(values[available[..., index]]).all():
            raise ValueError(f"{source}: nonfinite available {key} features")
    if arrays["quality"].shape != (*available.shape, QUALITY_DIM):
        raise ValueError(f"{source}: quality must have shape [N, T, 3, 5]")
    if not np.isfinite(arrays["quality"][available]).all():
        raise ValueError(f"{source}: nonfinite observed quality")
    for key in ("ids", "split"):
        if arrays[key].shape != (count,) or arrays[key].dtype.kind not in "US":
            raise ValueError(f"{source}: {key} must be a fixed-width string vector")
    if len(set(arrays["ids"].astype(str))) != count:
        raise ValueError(f"{source}: duplicate demonstration IDs")
    if not set(arrays["split"].astype(str)).issubset({"train", "val", "test"}):
        raise ValueError(f"{source}: split labels must be train, val, or test")


def require_same_samples(reference: dict[str, np.ndarray], other: dict[str, np.ndarray], source: str) -> None:
    for key in ("ids", "labels", "split"):
        if not np.array_equal(reference[key], other[key]):
            raise ValueError(f"{source}: {key} differs from the clean cache; rows may not be realigned silently")
    if reference["available"].shape != other["available"].shape:
        raise ValueError(f"{source}: temporal shape differs from the clean cache")


class TrainStandardizer:
    """Statistics are fitted exclusively on available CLEAN training samples."""

    def __init__(self, statistics: dict[str, dict[str, np.ndarray]], train_ids: list[str]):
        self.statistics = statistics
        self.train_ids = train_ids

    @classmethod
    def fit(cls, arrays: dict[str, np.ndarray]):
        train_indices = np.flatnonzero(arrays["split"].astype(str) == "train")
        if not len(train_indices):
            raise ValueError("A clean training split is required to fit normalization")
        available = arrays["available"][train_indices].astype(bool)
        statistics: dict[str, dict[str, np.ndarray]] = {}
        for index, key in enumerate(MODALITY_NAMES):
            values = arrays[key][train_indices][available[..., index]].astype(np.float64)
            if not len(values):
                raise ValueError(f"No available training observations for modality {key}")
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            statistics[key] = {"mean": mean.astype(np.float32), "std": np.where(std > 1e-6, std, 1.0).astype(np.float32)}
        quality_means = []
        quality_stds = []
        for index in range(3):
            values = arrays["quality"][train_indices, :, index, :][available[..., index]].astype(np.float64)
            quality_means.append(values.mean(axis=0))
            std = values.std(axis=0)
            quality_stds.append(np.where(std > 1e-6, std, 1.0))
        statistics["quality"] = {"mean": np.asarray(quality_means, dtype=np.float32), "std": np.asarray(quality_stds, dtype=np.float32)}
        return cls(statistics, arrays["ids"][train_indices].astype(str).tolist())

    def transform(self, arrays: dict[str, np.ndarray], indices: np.ndarray | int) -> dict[str, np.ndarray]:
        available = arrays["available"][indices].astype(bool, copy=True)
        transformed = {}
        for index, key in enumerate(MODALITY_NAMES):
            values = np.asarray(arrays[key][indices], dtype=np.float32)
            values = (values - self.statistics[key]["mean"]) / self.statistics[key]["std"]
            transformed[key] = np.where(available[..., index, None], values, 0.0).astype(np.float32)
        quality = (arrays["quality"][indices].astype(np.float32) - self.statistics["quality"]["mean"]) / self.statistics["quality"]["std"]
        transformed["quality"] = np.where(available[..., None], quality, 0.0).astype(np.float32)
        transformed["available"] = available
        return transformed

    def state_dict(self) -> dict[str, Any]:
        return {"statistics": {key: {name: torch.from_numpy(value.copy()) for name, value in values.items()} for key, values in self.statistics.items()}, "train_ids": self.train_ids, "fit_source": "clean/train/available_only"}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]):
        return cls({key: {name: value.detach().cpu().numpy().copy() for name, value in values.items()} for key, values in state["statistics"].items()}, list(state["train_ids"]))


def drop_one_modality(sample: dict[str, np.ndarray], rng: np.random.Generator, probability: float, active: tuple[int, ...]) -> None:
    choices = [index for index in active if sample["available"][..., index].any()]
    if rng.random() < probability and len(choices) >= 2:
        selected = int(rng.choice(choices))
        sample["available"][..., selected] = False
        sample[MODALITY_NAMES[selected]][...] = 0.0
        sample["quality"][..., selected, :] = 0.0


class TrainingSamples(Dataset):
    def __init__(self, caches: dict[str, dict[str, np.ndarray]], standardizer: TrainStandardizer, method: str, seed: int, clean_probability: float, modality_dropout: float):
        self.caches = caches
        self.clean = caches["clean"]
        self.standardizer = standardizer
        self.indices = np.flatnonzero(self.clean["split"].astype(str) == "train")
        self.augmentations = tuple(key for key in caches if key != "clean")
        self.method = method
        self.seed = seed
        self.epoch = 0
        self.clean_probability = clean_probability
        self.modality_dropout = modality_dropout if method not in (*MODALITY_NAMES, "v_first_frame", "gated_no_dropout") else 0.0

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[index])
        rng = np.random.default_rng(stable_seed(self.seed, self.epoch, self.clean["ids"][row], "augmentation"))
        condition = "clean"
        if self.augmentations and rng.random() >= self.clean_probability:
            condition = self.augmentations[int(rng.integers(len(self.augmentations)))]
        sample = self.standardizer.transform(self.caches[condition], row)
        dropout_rng = np.random.default_rng(stable_seed(self.seed, self.epoch, self.clean["ids"][row], "modality_dropout"))
        drop_one_modality(sample, dropout_rng, self.modality_dropout, active_modalities(self.method))
        sample["labels"] = np.asarray(self.clean["labels"][row], dtype=np.int64)
        return {key: torch.from_numpy(np.asarray(value)) for key, value in sample.items()}


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    if valid is None:
        valid = np.isfinite(probabilities).all(axis=-1)
    valid = np.asarray(valid, dtype=bool)
    output: dict[str, Any] = {"n_total": int(len(labels)), "n_valid": int(valid.sum()), "n_not_applicable": int((~valid).sum()), "label_order": list(LABEL_NAMES)}
    if not valid.any():
        return {**output, "status": "not_applicable", "macro_f1": None, "accuracy": None, "per_class": None, "confusion_matrix": None}
    y_true = labels[valid]
    y_pred = probabilities[valid].argmax(axis=-1)
    return {**output, "status": "ok" if valid.all() else "partial", "macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(len(LABEL_NAMES)), average="macro", zero_division=0)), "accuracy": float(accuracy_score(y_true, y_pred)), "per_class": classification_report(y_true, y_pred, labels=np.arange(len(LABEL_NAMES)), target_names=LABEL_NAMES, output_dict=True, zero_division=0), "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(len(LABEL_NAMES))).tolist()}


@torch.inference_mode()
def predict(model: nn.Module, standardizer: TrainStandardizer, arrays: dict[str, np.ndarray], indices: np.ndarray, *, batch_size: int = 32, device: str | torch.device = "cpu", sampling_seed: int = 1042, embrace_mc_samples: int = 1) -> dict[str, np.ndarray]:
    if embrace_mc_samples < 1:
        raise ValueError("EmbraceNet Monte Carlo sample count must be positive")
    model.eval()
    device = torch.device(device)
    count = len(indices)
    steps = 1 if getattr(model, "method", None) == "v_first_frame" else arrays["available"].shape[1]
    probabilities = np.zeros((count, len(LABEL_NAMES)), dtype=np.float64)
    weights = np.full((count, steps, 3), np.nan, dtype=np.float32)
    valid = np.zeros(count, dtype=bool)
    effective_available = np.zeros((count, steps, 3), dtype=bool)
    repeats = embrace_mc_samples if getattr(model, "method", None) == "embrace" else 1
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        for repeat in range(repeats):
            torch.manual_seed(sampling_seed + 1009 * repeat)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sampling_seed + 1009 * repeat)
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                inputs = standardizer.transform(arrays, indices[start:stop])
                batch = {key: torch.from_numpy(value).to(device) for key, value in inputs.items()}
                result = model(batch)
                probabilities[start:stop] += torch.softmax(result["logits"], dim=-1).cpu().numpy() / repeats
                valid[start:stop] = result["valid"].cpu().numpy()
                effective_available[start:stop] = result["effective_available"].cpu().numpy()
                if result["weights"] is not None:
                    weights[start:stop] = result["weights"].cpu().numpy()
    probabilities = probabilities.astype(np.float32)
    probabilities[~valid] = np.nan
    weights[~valid] = np.nan
    return {"probabilities": probabilities, "weights": weights, "valid": valid, "available": effective_available}


def save_checkpoint(path: Path, model: nn.Module, standardizer: TrainStandardizer, metadata: dict[str, Any], optimizer: torch.optim.Optimizer | None = None) -> None:
    checkpoint = {"format_version": CHECKPOINT_VERSION, "model_config": model.config(), "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "standardizer": standardizer.state_dict(), "label_order": list(LABEL_NAMES), "metadata": metadata}
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION or checkpoint.get("label_order") != list(LABEL_NAMES):
        raise ValueError(f"Incompatible checkpoint format or label order: {path}")
    fingerprint = checkpoint.get("metadata", {}).get("input_fingerprint")
    if fingerprint is not None:
        expected_train_ids = fingerprint.get("split_ids", {}).get("train")
        if expected_train_ids is None or checkpoint["standardizer"].get("train_ids") != expected_train_ids:
            raise ValueError(f"Checkpoint normalizer training IDs differ from the recorded split: {path}")
        if checkpoint["standardizer"].get("fit_source") != "clean/train/available_only":
            raise ValueError(f"Checkpoint normalization source is not the clean training split: {path}")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, TrainStandardizer.from_state_dict(checkpoint["standardizer"]), checkpoint


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    max_epochs: int = 50
    patience: int = 8
    projection_dim: int = 128
    hidden_dim: int = 128
    clean_probability: float = 0.5
    modality_dropout: float = 0.3
    augmentations: tuple[str, ...] = DEFAULT_AUGMENTATIONS
    threads: int = 3
    device: str = "cpu"
    embrace_mc_samples: int = 1

    def validate(self) -> None:
        if min(self.batch_size, self.max_epochs, self.patience, self.projection_dim, self.hidden_dim, self.threads, self.embrace_mc_samples) < 1:
            raise ValueError("Training counts, widths and thread counts must be positive")
        if not 0 <= self.clean_probability <= 1 or not 0 <= self.modality_dropout <= 1:
            raise ValueError("Augmentation probabilities must lie in [0, 1]")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("AdamW learning rate must be positive and weight decay nonnegative")


def input_fingerprint(caches: dict[str, dict[str, np.ndarray]], cache_paths: dict[str, Path]) -> dict[str, Any]:
    clean = caches["clean"]
    splits = {split: clean["ids"][clean["split"].astype(str) == split].astype(str).tolist() for split in ("train", "val", "test")}
    return {"cache_sha256": {name: file_sha256(path) for name, path in cache_paths.items()}, "split_ids": splits, "split_ids_sha256": hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest(), "augmentation_selection": "predeclared; clean 0.5, each of four corrupted caches 0.125 by default", "metadata_is_not_model_input": True}


def peak_rss_mb() -> float:
    divisor = 1024 * 1024 if platform.system() == "Darwin" else 1024
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor)


def train_run(method: str, seed: int, caches: dict[str, dict[str, np.ndarray]], standardizer: TrainStandardizer, output_dir: Path, config: TrainingConfig, fingerprint: dict[str, Any]) -> dict[str, Any]:
    if method == "late":
        raise ValueError("Use assemble_late_fusion for the probability ensemble")
    seed_everything(seed, config.threads)
    device = torch.device(config.device)
    clean = caches["clean"]
    val_indices = np.flatnonzero(clean["split"].astype(str) == "val")
    if not len(val_indices):
        raise ValueError("A validation split is required; test samples cannot replace validation")
    dataset = TrainingSamples(caches, standardizer, method, seed, config.clean_probability, config.modality_dropout)
    model = FusionClassifier(method, len(LABEL_NAMES), config.projection_dim, config.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    run_config = {"method": method, "seed": seed, "training": asdict(config), "input": fingerprint, "architecture": model.config(), "parameter_counts": parameter_counts(model), "checkpoint_selection": "maximum clean validation macro-F1; strict improvements only; earliest tied epoch", "standardizer_fit": "clean training split only", "whole_modality_dropout": "p=0.3 drops exactly one uniformly selected available modality; only when at least two active modalities are available", "effective_dropout_probability": dataset.modality_dropout, "augmentation_rng": "SHA-256(seed, epoch, demonstration ID), independent of model initialization", "embrace_evaluation": {"protocol": "fixed ordered batches, RNG reset to seed+100000 for each evaluation; MC repeats use +1009", "mc_samples": config.embrace_mc_samples, "batch_size": config.batch_size}, "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device), "threads": torch.get_num_threads(), "platform": platform.platform()}}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", run_config)
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    fields = ("epoch", "train_loss", "train_accuracy", "val_macro_f1", "val_accuracy", "epoch_seconds", "elapsed_seconds", "checkpoint_selected", "learning_rate")
    with (output_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, config.max_epochs + 1):
            epoch_start = time.perf_counter()
            dataset.epoch = epoch
            generator = torch.Generator().manual_seed(stable_seed(seed, epoch, "shuffle"))
            loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0, drop_last=False)
            model.train()
            total_loss = 0.0
            correct = 0
            seen = 0
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                labels = batch.pop("labels")
                optimizer.zero_grad(set_to_none=True)
                result = model(batch)
                if not result["valid"].all():
                    raise ValueError(f"{method}: a training demonstration has no available active modality")
                loss = loss_fn(result["logits"], labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                count = len(labels)
                total_loss += float(loss.detach()) * count
                correct += int((result["logits"].argmax(dim=-1) == labels).sum())
                seen += count
            val_predictions = predict(model, standardizer, clean, val_indices, batch_size=config.batch_size, device=device, sampling_seed=seed + 100000, embrace_mc_samples=config.embrace_mc_samples)
            metrics = classification_metrics(clean["labels"][val_indices], val_predictions["probabilities"], val_predictions["valid"])
            if metrics["n_valid"] != len(val_indices):
                raise ValueError("Clean validation includes unavailable inputs; fix or document the sample contract before selection")
            score = metrics["macro_f1"]
            improved = score > best_score + 1e-12
            if improved:
                best_score = score
                best_epoch = epoch
                stale_epochs = 0
                save_checkpoint(output_dir / "best.pt", model, standardizer, {"method": method, "seed": seed, "epoch": epoch, "validation_metrics": metrics, "training_config": asdict(config), "input_fingerprint": fingerprint}, optimizer)
                np.savez_compressed(output_dir / "best_validation_predictions.npz", ids=clean["ids"][val_indices], labels=clean["labels"][val_indices], **val_predictions)
            else:
                stale_epochs += 1
            elapsed = time.perf_counter() - start_time
            writer.writerow({"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen, "val_macro_f1": score, "val_accuracy": metrics["accuracy"], "epoch_seconds": time.perf_counter() - epoch_start, "elapsed_seconds": elapsed, "checkpoint_selected": int(improved), "learning_rate": optimizer.param_groups[0]["lr"]})
            stream.flush()
            print(f"{method} seed={seed} epoch={epoch:02d} loss={total_loss / seen:.4f} val_f1={score:.4f} best={best_score:.4f} stale={stale_epochs}/{config.patience}", flush=True)
            if stale_epochs >= config.patience:
                break
    result = {"status": "complete", "method": method, "seed": seed, "best_epoch": best_epoch, "epochs_completed": epoch, "best_validation_macro_f1": best_score, "training_seconds": time.perf_counter() - start_time, "early_stopped": stale_epochs >= config.patience, "parameter_counts": parameter_counts(model), "process_peak_rss_mb": peak_rss_mb(), "process_peak_rss_note": "Process lifetime high-water mark; shared feature caches and prior runs are included, not isolated per-model memory", "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None, "device": str(device), "checkpoint": "best.pt", "test_used_for_selection": False}
    write_json(output_dir / "run.json", result)
    return result


def assemble_late_fusion(seed: int, runs_root: Path, clean: dict[str, np.ndarray], standardizer: TrainStandardizer, config: TrainingConfig, fingerprint: dict[str, Any]) -> dict[str, Any]:
    model = LateFusionClassifier(len(LABEL_NAMES), config.projection_dim, config.hidden_dim)
    component_records = {}
    for key in MODALITY_NAMES:
        directory = runs_root / key / f"seed_{seed}"
        branch, branch_standardizer, checkpoint = load_checkpoint(directory / "best.pt")
        if branch.config() != model.branches[key].config():
            raise ValueError(f"Late fusion branch architecture mismatch for {key}")
        if checkpoint["metadata"]["input_fingerprint"] != fingerprint:
            raise ValueError(f"Late fusion branch {key} was trained on a different input snapshot")
        for name, values in standardizer.statistics.items():
            if any(not np.array_equal(values[field], branch_standardizer.statistics[name][field]) for field in values):
                raise ValueError("Late fusion branches do not share clean-training standardization")
        model.branches[key].load_state_dict(branch.state_dict())
        component_records[key] = json.loads((directory / "run.json").read_text())
    model.to(config.device)
    indices = np.flatnonzero(clean["split"].astype(str) == "val")
    predictions = predict(model, standardizer, clean, indices, batch_size=config.batch_size, device=config.device, sampling_seed=seed + 100000)
    metrics = classification_metrics(clean["labels"][indices], predictions["probabilities"], predictions["valid"])
    output_dir = runs_root / "late" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output_dir / "best.pt", model, standardizer, {"method": "late", "seed": seed, "epoch": None, "validation_metrics": metrics, "training_config": asdict(config), "input_fingerprint": fingerprint, "selection": "Component V/T/S best validation checkpoints; no fitted ensemble weights"})
    np.savez_compressed(output_dir / "best_validation_predictions.npz", ids=clean["ids"][indices], labels=clean["labels"][indices], **predictions)
    write_json(output_dir / "config.json", {"method": "late", "seed": seed, "training": asdict(config), "input": fingerprint, "architecture": model.config(), "components": {key: f"../../{key}/seed_{seed}/best.pt" for key in MODALITY_NAMES}, "fusion": "Equal class-probability average, renormalized over surviving unimodal branches; no new training"})
    result = {"status": "complete", "method": "late", "seed": seed, "best_epoch": None, "epochs_completed": None, "best_validation_macro_f1": metrics["macro_f1"], "training_seconds": sum(record["training_seconds"] for record in component_records.values()), "training_seconds_note": "Sum of the three component training runs; branches are reused", "component_best_epochs": {key: record["best_epoch"] for key, record in component_records.items()}, "parameter_counts": parameter_counts(model), "device": config.device, "checkpoint": "best.pt", "test_used_for_selection": False}
    write_json(output_dir / "run.json", result)
    print(f"late seed={seed}: assembled three selected unimodal checkpoints, val_f1={metrics['macro_f1']:.4f}", flush=True)
    return result


def train_all(features_root: Path, runs_root: Path, methods: list[str], seeds: list[int], config: TrainingConfig, *, overwrite: bool = False) -> list[dict[str, Any]]:
    config.validate()
    if any(method not in SUPPORTED_METHODS for method in methods):
        raise ValueError(f"Unknown method; expected one of {SUPPORTED_METHODS}")
    cache_paths = {name: features_root / f"{name}.npz" for name in ("clean", *config.augmentations)}
    missing = [str(path) for path in cache_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Real clean/augmentation feature caches must exist before training: {missing}")
    caches = {name: load_cache(path) for name, path in cache_paths.items()}
    for name, arrays in caches.items():
        require_same_samples(caches["clean"], arrays, name)
    if caches["clean"]["available"].shape[1] != 16:
        raise ValueError("The declared training protocol requires 16 temporal samples")
    standardizer = TrainStandardizer.fit(caches["clean"])
    fingerprint = input_fingerprint(caches, cache_paths)
    runs_root.mkdir(parents=True, exist_ok=True)
    snapshot_path = runs_root / "input_snapshot.json"
    if snapshot_path.is_file() and json.loads(snapshot_path.read_text()) != fingerprint:
        raise ValueError(f"Output root already belongs to a different feature/split snapshot: {runs_root}; choose a new output root")
    write_json(snapshot_path, fingerprint)
    completed_index_path = runs_root / "completed_runs.json"
    completed_records = {}
    if completed_index_path.is_file():
        for record in json.loads(completed_index_path.read_text()):
            completed_records[(record["method"], record["seed"])] = record
    method_order = [method for method in methods if method != "late"] + (["late"] if "late" in methods else [])
    results = []
    for seed in seeds:
        for method in method_order:
            output_dir = runs_root / method / f"seed_{seed}"
            completed_path = output_dir / "run.json"
            if completed_path.is_file() and not overwrite:
                existing = json.loads(completed_path.read_text())
                existing_config = json.loads((output_dir / "config.json").read_text())
                expected_training = json.loads(json.dumps(asdict(config)))
                if existing.get("status") != "complete" or existing_config.get("input") != fingerprint or existing_config.get("training") != expected_training or not (output_dir / "best.pt").is_file():
                    raise ValueError(f"Existing run differs from the requested protocol: {output_dir}; use a new output root")
                print(f"Reusing verified completed run: {output_dir}", flush=True)
                results.append(existing)
                completed_records[(method, seed)] = existing
                continue
            if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
                raise ValueError(f"Partial run already exists: {output_dir}; use --overwrite explicitly or a new output root")
            if method == "late":
                seed_everything(seed, config.threads)
                record = assemble_late_fusion(seed, runs_root, caches["clean"], standardizer, config, fingerprint)
            else:
                record = train_run(method, seed, caches, standardizer, output_dir, config, fingerprint)
            results.append(record)
            completed_records[(method, seed)] = record
            write_json(completed_index_path, list(completed_records.values()))
    return results
