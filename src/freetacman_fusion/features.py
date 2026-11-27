"""Frozen visual features and observable quality from real sampled sensor streams."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18


CONDITIONS = ["clean", "v_noise_005", "t_noise_005", "v_occ_030", "t_occ_030", "v_noise_002", "v_noise_010", "t_noise_002", "t_noise_010", "v_occ_010", "v_occ_050", "t_occ_010", "t_occ_050"]
QUALITY_NAMES = {"images": ["brightness", "contrast", "log_laplacian_energy", "clipped_fraction", "flat_fraction"], "state": ["finite_fraction", "position_step", "rotation_step", "gripper_step", "constant_fraction"]}


def stable_seed(sample_id: str, condition: str, camera: int) -> int:
    return int.from_bytes(hashlib.sha256(f"20261127:{sample_id}:{condition}:{camera}".encode()).digest()[:8], "little")


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    if frames.shape[2:4] == (size, size):
        return frames.copy()
    return np.stack([np.stack([cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) for image in step]) for step in frames])


def corrupt_frames(frames: np.ndarray, condition: str, sample_id: str) -> np.ndarray:
    """Apply corruption in pixel space before ImageNet normalization and encoding."""
    output = frames.astype(np.float32) / 255.0
    if condition == "clean":
        return output
    modality, kind, level = condition.split("_")
    cameras = [0] if modality == "v" else [1, 2]
    strength = int(level) / 100.0
    for camera in cameras:
        rng = np.random.default_rng(stable_seed(sample_id, condition, camera))
        if kind == "noise":
            output[:, camera] = np.clip(output[:, camera] + rng.normal(0.0, strength, output[:, camera].shape), 0.0, 1.0)
        elif kind == "occ":
            height, width = output.shape[2:4]
            edge_h, edge_w = max(1, round(height * np.sqrt(strength))), max(1, round(width * np.sqrt(strength)))
            y = int(rng.integers(0, height - edge_h + 1))
            x = int(rng.integers(0, width - edge_w + 1))
            output[:, camera, y:y + edge_h, x:x + edge_w] = 0.5
        else:
            raise ValueError(f"Unknown pixel corruption: {condition}")
    return output


def image_quality(images: np.ndarray) -> np.ndarray:
    result = []
    for image in images:
        gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        result.append([gray.mean(), gray.std(), np.log1p(1000 * np.mean(lap ** 2)), np.mean((gray < 0.01) | (gray > 0.99)), np.mean(np.abs(lap) < 0.005)])
    return np.asarray(result, dtype=np.float32)


def state_quality(state: np.ndarray) -> np.ndarray:
    valid = np.isfinite(state)
    safe = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
    step = np.diff(safe, axis=0, prepend=safe[:1])
    return np.stack([valid.mean(-1), np.linalg.norm(step[:, :3], axis=-1), np.linalg.norm(step[:, 3:6], axis=-1), np.abs(step[:, 6]), np.mean(np.abs(step) < 1e-6, axis=-1)], axis=-1).astype(np.float32)


class FrozenEncoder:
    def __init__(self, device: str = "cpu", threads: int = 6, batch_size: int = 64):
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(self.device)
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters()) - sum(parameter.numel() for parameter in self.model.fc.parameters())
        self.model.fc = torch.nn.Identity()
        self.model.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]

    def __call__(self, images: np.ndarray) -> np.ndarray:
        output = []
        with torch.inference_mode():
            for offset in range(0, len(images), self.batch_size):
                value = torch.from_numpy(np.ascontiguousarray(images[offset:offset + self.batch_size].transpose(0, 3, 1, 2))).to(self.device, dtype=torch.float32)
                value = (value - self.mean) / self.std
                output.append(self.model(value).cpu().numpy())
        return np.concatenate(output).astype(np.float32)


def build_cache(manifest_path: Path, samples_root: Path, output_root: Path, conditions: list[str], image_size: int = 128, threads: int = 6, device: str = "cpu", batch_size: int = 64, limit: int = 0) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    demos = manifest["demos"]
    if limit:
        demos = demos[:limit]
    missing = [item["demo_id"] for item in demos if not (samples_root / (item["demo_id"] + ".npz")).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} prepared samples, first: {missing[:3]}")
    output_root.mkdir(parents=True, exist_ok=True)
    encoder = FrozenEncoder(device, threads, batch_size)
    ids = np.asarray([item["demo_id"] for item in demos])
    labels = np.asarray([item["label"] for item in demos], dtype=np.int64)
    splits = np.asarray([item["split"] for item in demos])
    weight_path = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    metadata = {"dataset_revision": manifest["revision"], "split_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "image_size": image_size, "encoder": "torchvision.resnet18.IMAGENET1K_V1", "encoder_weight_url": ResNet18_Weights.IMAGENET1K_V1.url, "encoder_weight_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(), "frozen": True, "encoder_parameters": encoder.parameter_count, "feature_dimensions": [512, 1024, 7], "quality_names": QUALITY_NAMES, "pixel_corruption_seed": 20261127, "image_resize": "224px stored RGB to square encoder input using OpenCV INTER_AREA; no crop", "occlusion": {"fill_rgb": [0.5, 0.5, 0.5], "position": "SHA256 seed per demonstration, condition and camera; held constant through the sequence", "realized_area": {str(area): (round(image_size * np.sqrt(area)) / image_size) ** 2 for area in (0.1, 0.3, 0.5)}}, "normalization": "ImageNet RGB mean/std; feature and state statistics are fit later using training only", "device": device, "threads": threads, "samples": len(demos), "conditions": {}}
    receipt_path = output_root / "extraction.json"
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        for key in ("split_sha256", "image_size", "encoder", "samples"):
            if previous.get(key) != metadata[key]:
                raise ValueError(f"Existing cache metadata mismatch: {key}")
        metadata["conditions"].update(previous.get("conditions", {}))
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
        destination = output_root / f"{condition}.npz"
        if destination.exists() and condition in metadata["conditions"]:
            with np.load(destination, allow_pickle=False) as existing:
                if not np.array_equal(existing["ids"], ids):
                    raise ValueError(f"Cache row identity mismatch: {condition}")
            print(f"reuse {condition}", flush=True)
            continue
        clean = None
        if condition != "clean":
            with np.load(output_root / "clean.npz", allow_pickle=False) as source:
                clean = {key: source[key] for key in ("v", "t", "s", "quality", "available")}
        values = {"v": np.zeros((len(demos), 16, 512), np.float32), "t": np.zeros((len(demos), 16, 1024), np.float32), "s": np.zeros((len(demos), 16, 7), np.float32), "quality": np.zeros((len(demos), 16, 3, 5), np.float32), "available": np.ones((len(demos), 16, 3), np.float32)} if clean is None else clean
        started = time.perf_counter()
        for index, item in enumerate(demos):
            with np.load(samples_root / f"{item['demo_id']}.npz", allow_pickle=False) as sample:
                frames = resize_frames(sample["frames"], image_size)
                state = sample["state"].astype(np.float32)
            frames = corrupt_frames(frames, condition, item["demo_id"])
            cameras = [0, 1, 2] if condition == "clean" else ([0] if condition.startswith("v_") else [1, 2])
            features = encoder(frames[:, cameras].reshape(-1, image_size, image_size, 3)).reshape(16, len(cameras), 512)
            if 0 in cameras:
                values["v"][index] = features[:, 0]
                values["quality"][index, :, 0] = image_quality(frames[:, 0])
            if 1 in cameras:
                start = 1 if condition == "clean" else 0
                values["t"][index] = features[:, start:].reshape(16, 1024)
                values["quality"][index, :, 1] = 0.5 * (image_quality(frames[:, 1]) + image_quality(frames[:, 2]))
            if condition == "clean":
                if not np.isfinite(state).all():
                    raise ValueError(f"Nonfinite prepared state: {item['demo_id']}")
                values["s"][index] = state
                values["quality"][index, :, 2] = state_quality(state)
            if (index + 1) % 40 == 0 or index + 1 == len(demos):
                print(f"{condition} {index + 1}/{len(demos)} {time.perf_counter() - started:.1f}s", flush=True)
        temporary = output_root / f"{condition}.tmp.npz"
        np.savez_compressed(temporary, **values, ids=ids, labels=labels, split=splits)
        temporary.replace(destination)
        elapsed = time.perf_counter() - started
        metadata["conditions"][condition] = {"seconds": elapsed, "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "bytes": destination.stat().st_size, "pixel_space": True}
        receipt_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"saved {condition} {elapsed:.1f}s", flush=True)
    return metadata
