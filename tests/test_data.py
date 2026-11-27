"""Synthetic unit checks; these arrays are never reported as experimental data."""

import csv
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from freetacman_fusion.data import FORCED_TRAIN, ROOT, TASKS, duplicate_groups, freeze_splits, read_trajectory, relative_state, uniform_indices


def test_uniform_indices_preserve_order_and_recording_ends():
    indices = uniform_indices(240)
    assert indices.shape == (16,)
    assert indices[0] == 0 and indices[-1] == 239
    assert np.all(np.diff(indices) > 0)
    with pytest.raises(ValueError, match="at least"):
        uniform_indices(15)


def test_relative_state_removes_global_offsets_and_quaternion_sign():
    rotations = Rotation.from_euler("z", np.asarray([[50], [70], [90]]), degrees=True)
    xyzw = rotations.as_quat()
    wxyz = xyzw[:, (3, 0, 1, 2)]
    wxyz[1] *= -1
    position = np.asarray([[10, 20, 30], [11, 22, 33], [12, 24, 36]], dtype=float)
    gripper = np.asarray([40, 50, 35], dtype=float)
    state = relative_state(position, wxyz, gripper)
    np.testing.assert_allclose(state[0], np.zeros(7), atol=1e-7)
    np.testing.assert_allclose(state[:, :3], position - position[0], atol=1e-7)
    np.testing.assert_allclose(state[:, 5], np.deg2rad([0, 20, 40]), atol=1e-7)
    np.testing.assert_allclose(state[:, 6], [0, 10, -5])
    shifted = relative_state(position + 1000, wxyz * 2, gripper + 1000)
    np.testing.assert_allclose(state, shifted, atol=1e-7)


def test_relative_rotation_uses_initial_coordinate_frame():
    initial = Rotation.from_euler("xyz", [30, 40, 50], degrees=True)
    relative = Rotation.from_euler("x", 20, degrees=True)
    xyzw = np.stack([initial.as_quat(), (initial * relative).as_quat()])
    state = relative_state(np.zeros((2, 3)), xyzw[:, (3, 0, 1, 2)], np.zeros(2))
    np.testing.assert_allclose(state[1, 3:6], [np.deg2rad(20), 0, 0], atol=1e-7)


def test_invalid_state_is_rejected_without_hidden_imputation():
    with pytest.raises(ValueError, match="zero-norm"):
        relative_state(np.zeros((2, 3)), np.zeros((2, 4)), np.zeros(2))
    with pytest.raises(ValueError, match="Nonfinite"):
        relative_state(np.full((2, 3), np.nan), np.ones((2, 4)), np.zeros(2))


def test_repeated_source_timestamps_preserve_order_and_are_audited(tmp_path):
    path = tmp_path / "synthetic_trajectory.csv"
    columns = ["timestamp", "TCP_pos_x", "TCP_pos_y", "TCP_pos_z", "quat_w", "quat_x", "quat_y", "quat_z", "gripper_distance"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index in range(16):
            writer.writerow([100 + max(0, index - 1), index, 0, 0, 1, 0, 0, 0, 10])
    recording = read_trajectory(path)
    np.testing.assert_array_equal(recording["indices"], np.arange(16))
    np.testing.assert_array_equal(recording["state"][:, 0], np.arange(16))
    assert recording["timestamps"][0] == recording["timestamps"][1]
    assert recording["repeated_timestamp_intervals"] == 1


def test_actual_frozen_split_is_complete_disjoint_and_reproducible():
    manifest = json.loads((ROOT / "manifests/splits.json").read_text())
    inventory = json.loads((ROOT / "manifests/inventory.json").read_text())
    assert freeze_splits(inventory, 80, 42) == manifest
    assert len(manifest["demos"]) == 640
    ids = [demo["demo_id"] for demo in manifest["demos"]]
    assert len(set(ids)) == len(ids)
    for task in TASKS:
        for split, count in (("train", 56), ("val", 12), ("test", 12)):
            assert sum(demo["task"] == task and demo["split"] == split for demo in manifest["demos"]) == count
    train_ids = {demo["demo_id"] for demo in manifest["demos"] if demo["split"] == "train"}
    assert FORCED_TRAIN.issubset(train_ids)
    hash_splits = {}
    for demo in manifest["demos"]:
        for source in demo["files"].values():
            hash_splits.setdefault(source["sha256"], set()).add(demo["split"])
    assert all(len(splits) == 1 for splits in hash_splits.values())


def test_source_duplicate_grouping_is_transitive():
    fixture = {"complete_demos": [{"demo_id": name} for name in ("A_1", "A_2", "A_3", "B_1")], "repeated_source_hashes": [{"occurrences": [{"demo_id": "A_1"}, {"demo_id": "A_2"}]}, {"occurrences": [{"demo_id": "A_2"}, {"demo_id": "A_3"}]}]}
    assert duplicate_groups(fixture) == [["A_1", "A_2", "A_3"]]
