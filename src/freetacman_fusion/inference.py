"""Inference from already decoded sampled frames, with explicit sensor masks."""

from pathlib import Path

import numpy as np

from .features import corrupt_frames, image_quality, resize_frames, state_quality


def encode_sample(frames, state, encoder, *, sample_id="sample", condition="clean", image_size=128, modalities=(0, 1, 2)):
    steps = len(state)
    result = {"v": np.zeros((1, steps, 512), np.float32), "t": np.zeros((1, steps, 1024), np.float32), "s": np.zeros((1, steps, 7), np.float32), "quality": np.zeros((1, steps, 3, 5), np.float32), "available": np.zeros((1, steps, 3), bool)}
    cameras = ([0] if 0 in modalities else []) + ([1, 2] if 1 in modalities else [])
    if cameras:
        images = corrupt_frames(resize_frames(frames, image_size), condition, sample_id)
        features = encoder(images[:, cameras].reshape(-1, image_size, image_size, 3)).reshape(steps, len(cameras), 512)
        if 0 in modalities:
            result["v"][0] = features[:, 0]
            result["quality"][0, :, 0] = image_quality(images[:, 0])
        if 1 in modalities:
            start = int(0 in modalities)
            result["t"][0] = features[:, start:].reshape(steps, 1024)
            result["quality"][0, :, 1] = (image_quality(images[:, 1]) + image_quality(images[:, 2])) / 2
    if 2 in modalities:
        result["s"][0] = state
        result["quality"][0, :, 2] = state_quality(state)
    result["available"][:, :, list(modalities)] = True
    result.update(ids=np.asarray([sample_id]), labels=np.asarray([0], np.int64), split=np.asarray(["test"]))
    return result


def load_sample(path: Path):
    with np.load(path, allow_pickle=False) as source:
        return source["frames"].copy(), source["state"].copy()
