"""Semantic checks for pixel corruptions used in the reported robustness protocol."""

import numpy as np

from freetacman_fusion.features import corrupt_frames, state_quality


def test_noise_reproducible_and_modality_specific():
    frames = np.full((16, 3, 32, 32, 3), 128, dtype=np.uint8)
    first = corrupt_frames(frames, "t_noise_005", "unit_demo")
    second = corrupt_frames(frames, "t_noise_005", "unit_demo")
    assert np.array_equal(first, second)
    assert np.array_equal(first[:, 0], frames[:, 0].astype(np.float32) / 255.0)
    assert 0.045 < (first[:, 1] - 128 / 255).std() < 0.055
    assert first.min() >= 0 and first.max() <= 1


def test_occlusion_location_persists_through_time():
    frames = np.full((16, 3, 100, 100, 3), 240, dtype=np.uint8)
    altered = corrupt_frames(frames, "v_occ_030", "unit_demo")
    masks = np.all(altered[:, 0] == 0.5, axis=-1)
    assert np.all(masks == masks[:1])
    assert abs(masks[0].mean() - 0.30) < 0.01
    assert np.array_equal(altered[:, 1:], frames[:, 1:].astype(np.float32) / 255.0)


def test_state_quality_uses_observed_validity():
    state = np.zeros((16, 7), dtype=np.float32)
    state[3, 0] = np.nan
    quality = state_quality(state)
    assert quality.shape == (16, 5)
    assert np.isfinite(quality).all()
    assert np.isclose(quality[3, 0], 6 / 7)
