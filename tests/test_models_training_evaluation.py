"""Synthetic fixtures test contracts only; they are not experimental evidence."""

from pathlib import Path
import hashlib
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freetacman_fusion.evaluation import Condition, apply_condition, balanced_robustness, evaluation_conditions, evaluate_all
from freetacman_fusion.models import ALL_METHODS, FusionClassifier, LateFusionClassifier
from freetacman_fusion.training import TrainStandardizer, TrainingSamples, TrainingConfig, classification_metrics, drop_one_modality, load_checkpoint, predict, save_checkpoint, validate_cache, train_all


@pytest.fixture
def synthetic_cache():
    rng = np.random.default_rng(318)
    count = 8
    return {"v": rng.normal(size=(count, 16, 512)).astype(np.float32), "t": rng.normal(size=(count, 16, 1024)).astype(np.float32), "s": rng.normal(size=(count, 16, 7)).astype(np.float32), "quality": rng.normal(size=(count, 16, 3, 5)).astype(np.float32), "available": np.ones((count, 16, 3), dtype=bool), "labels": np.arange(count, dtype=np.int64), "ids": np.asarray([f"synthetic_unit_test_{index}" for index in range(count)]), "split": np.asarray(["train"] * 4 + ["val"] * 2 + ["test"] * 2)}


@pytest.fixture(autouse=True)
def small_runtime():
    torch.set_num_threads(2)
    torch.manual_seed(11)


def test_normalization_uses_only_clean_training_samples(synthetic_cache):
    initial = TrainStandardizer.fit(synthetic_cache)
    changed = {key: value.copy() for key, value in synthetic_cache.items()}
    for key in ("v", "t", "s", "quality"):
        changed[key][4:] = 1e6
    altered = TrainStandardizer.fit(changed)
    for key in initial.statistics:
        for field in initial.statistics[key]:
            np.testing.assert_array_equal(initial.statistics[key][field], altered.statistics[key][field])
    assert initial.train_ids == synthetic_cache["ids"][:4].tolist()


@pytest.mark.parametrize("method", [name for name in ALL_METHODS if name != "late"])
def test_unavailable_features_and_quality_cannot_change_prediction(method, synthetic_cache):
    standardizer = TrainStandardizer.fit(synthetic_cache)
    arrays = standardizer.transform(synthetic_cache, np.arange(2))
    arrays["available"][..., 1] = False
    batch = {key: torch.from_numpy(value) for key, value in arrays.items()}
    model = FusionClassifier(method, projection_dim=16, hidden_dim=8).eval()
    torch.manual_seed(91)
    first = model(batch)
    changed = {key: value.clone() for key, value in batch.items()}
    changed["t"][:] = float("nan")
    changed["quality"][..., 1, :] = 1e20
    torch.manual_seed(91)
    second = model(changed)
    torch.testing.assert_close(first["logits"], second["logits"], atol=0, rtol=0)
    if first["weights"] is not None:
        assert torch.equal(first["weights"][..., 1], torch.zeros_like(first["weights"][..., 1]))
        valid_timesteps = first["effective_available"].any(dim=-1)
        torch.testing.assert_close(first["weights"].sum(dim=-1)[valid_timesteps], torch.ones_like(first["weights"].sum(dim=-1)[valid_timesteps]))


def test_single_missing_input_is_not_applicable(synthetic_cache):
    arrays = {key: value.copy() for key, value in synthetic_cache.items()}
    arrays["available"][..., 0] = False
    standardizer = TrainStandardizer.fit(synthetic_cache)
    output = predict(FusionClassifier("v", projection_dim=16, hidden_dim=8), standardizer, arrays, np.arange(8))
    assert not output["valid"].any()
    assert np.isnan(output["probabilities"]).all()
    metrics = classification_metrics(arrays["labels"], output["probabilities"], output["valid"])
    assert metrics["status"] == "not_applicable"
    assert metrics["macro_f1"] is None and metrics["accuracy"] is None


def test_official_embracenet_is_unmodified_and_deterministic_at_evaluation(synthetic_cache):
    source = ROOT / "third_party/embracenet/embracenet_pytorch/embracenet.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "8b3414181bd77cf37bb2f5b39d43bb2ce6cbd73bcf5afa8dbccb6b4e1d11df05"
    standardizer = TrainStandardizer.fit(synthetic_cache)
    model = FusionClassifier("embrace", projection_dim=16, hidden_dim=8)
    first = predict(model, standardizer, synthetic_cache, np.arange(8), batch_size=3, sampling_seed=123)
    torch.randn(100)
    second = predict(model, standardizer, synthetic_cache, np.arange(8), batch_size=3, sampling_seed=123)
    np.testing.assert_array_equal(first["probabilities"], second["probabilities"])


def test_whole_modality_dropout_drops_exactly_one(synthetic_cache):
    sample = TrainStandardizer.fit(synthetic_cache).transform(synthetic_cache, 0)
    drop_one_modality(sample, np.random.default_rng(1), 1.0, (0, 1, 2))
    present = sample["available"].any(axis=0)
    assert present.sum() == 2
    dropped = int(np.flatnonzero(~present)[0])
    assert not sample[("v", "t", "s")[dropped]].any()
    assert not sample["quality"][:, dropped].any()
    remaining = sample.copy()
    remaining["available"] = np.zeros_like(sample["available"])
    remaining["available"][:, 0] = True
    drop_one_modality(remaining, np.random.default_rng(1), 1.0, (0, 1, 2))
    assert remaining["available"][:, 0].all()


def test_concat_and_gated_share_augmentation_and_dropout(synthetic_cache):
    corrupted = {key: value.copy() for key, value in synthetic_cache.items()}
    corrupted["v"] += 10
    corrupted["quality"][..., 0, :] += 2
    standardizer = TrainStandardizer.fit(synthetic_cache)
    caches = {"clean": synthetic_cache, "v_noise_005": corrupted}
    concat = TrainingSamples(caches, standardizer, "concat", 42, 0.5, 0.3)
    gated = TrainingSamples(caches, standardizer, "gated", 42, 0.5, 0.3)
    for epoch in (1, 2, 3):
        concat.epoch = gated.epoch = epoch
        for index in range(len(concat)):
            left, right = concat[index], gated[index]
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def test_late_fusion_renormalizes_surviving_branch(synthetic_cache):
    standardizer = TrainStandardizer.fit(synthetic_cache)
    batch = {key: torch.from_numpy(value) for key, value in standardizer.transform(synthetic_cache, np.arange(2)).items()}
    batch["available"][..., 0] = False
    batch["available"][..., 2] = False
    model = LateFusionClassifier(projection_dim=16, hidden_dim=8).eval()
    expected = torch.softmax(model.branches["t"](batch)["logits"], dim=-1)
    actual = torch.softmax(model(batch)["logits"], dim=-1)
    torch.testing.assert_close(actual, expected)
    weights = model(batch)["weights"]
    assert (weights[..., 1] == 1).all()
    assert (weights[..., (0, 2)] == 0).all()


def test_temporal_mismatch_uses_common_middle_window_and_shifts_both_tactile_views(synthetic_cache):
    arrays = {key: value.copy() for key, value in synthetic_cache.items()}
    for key in ("v", "t", "s"):
        arrays[key][:] = np.arange(16)[None, :, None]
    condition = Condition("test", "temporal_mismatch", temporal_mode="tactile", shift=2)
    result = apply_condition(arrays, condition)
    np.testing.assert_array_equal(result["v"][0, :, 0], np.arange(2, 14))
    np.testing.assert_array_equal(result["s"][0, :, 0], np.arange(2, 14))
    np.testing.assert_array_equal(result["t"][0, :, 0], np.arange(4, 16))
    np.testing.assert_array_equal(result["t"][0, :, 512], np.arange(4, 16))
    common = apply_condition(arrays, Condition("control", "temporal_common_control", temporal_mode="common", shift=-2))
    for key in ("v", "t", "s"):
        np.testing.assert_array_equal(common[key][0, :, 0], np.arange(12))


def test_balanced_score_averages_families_instead_of_pooling_conditions():
    records = []
    for family, count, value in (("missing", 6, 0.9), ("noise", 6, 0.6), ("occlusion", 6, 0.3)):
        records.extend({"family": family, "condition": f"{family}{index}", "macro_f1": value, "n_valid": 8, "n_total": 8} for index in range(count))
    records.append({"family": "missing", "condition": "missing_vts", "macro_f1": 0.0, "n_valid": 8, "n_total": 8})
    result = balanced_robustness(records)
    assert result["balanced_robustness_macro_f1"] == pytest.approx(0.6)
    assert result["families"]["missing"]["n_conditions"] == 6
    assert result["worst_non_temporal_condition"]["name"] != "missing_vts"
    records[0]["macro_f1"] = None
    records[0]["n_valid"] = 0
    partial = balanced_robustness(records)
    assert partial["balanced_robustness_macro_f1"] is None
    assert not partial["complete_comparable_coverage"]


def test_checkpoint_reload_preserves_probabilities_and_train_only_statistics(synthetic_cache, tmp_path):
    standardizer = TrainStandardizer.fit(synthetic_cache)
    model = FusionClassifier("gated", projection_dim=16, hidden_dim=8)
    original = predict(model, standardizer, synthetic_cache, np.arange(8))
    save_checkpoint(tmp_path / "model.pt", model, standardizer, {"unit_test_only": True})
    restored, restored_standardizer, _ = load_checkpoint(tmp_path / "model.pt")
    actual = predict(restored, restored_standardizer, synthetic_cache, np.arange(8))
    np.testing.assert_array_equal(original["probabilities"], actual["probabilities"])
    assert restored_standardizer.train_ids == standardizer.train_ids


def test_first_frame_diagnostic_does_not_read_later_frames(synthetic_cache):
    standardizer = TrainStandardizer.fit(synthetic_cache)
    model = FusionClassifier("v_first_frame", projection_dim=16, hidden_dim=8)
    first = predict(model, standardizer, synthetic_cache, np.arange(8))
    changed = {key: value.copy() for key, value in synthetic_cache.items()}
    changed["v"][:, 1:] += 10000
    changed["t"][:] += 10000
    changed["s"][:] += 10000
    second = predict(model, standardizer, changed, np.arange(8))
    np.testing.assert_array_equal(first["probabilities"], second["probabilities"])
    assert first["weights"].shape == (8, 1, 3)


def test_checkpoint_rejects_normalizer_from_wrong_split(synthetic_cache, tmp_path):
    standardizer = TrainStandardizer.fit(synthetic_cache)
    model = FusionClassifier("gated", projection_dim=16, hidden_dim=8)
    path = tmp_path / "wrong_normalizer.pt"
    save_checkpoint(path, model, standardizer, {"input_fingerprint": {"split_ids": {"train": ["wrong_training_id"]}}})
    with pytest.raises(ValueError, match="normalizer training IDs"):
        load_checkpoint(path)


def test_condition_contract_has_seven_subsets_and_fifteen_temporal_cases():
    conditions = evaluation_conditions()
    assert len([condition for condition in conditions if condition.family == "missing"]) == 7
    assert len([condition for condition in conditions if condition.family.startswith("temporal")]) == 15
    assert len({condition.name for condition in conditions}) == len(conditions)


def test_cache_rejects_duplicate_demonstrations(synthetic_cache):
    validate_cache(synthetic_cache)
    synthetic_cache["ids"][1] = synthetic_cache["ids"][0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_cache(synthetic_cache)


def test_training_selection_checkpoint_ensemble_and_evaluation_contract(synthetic_cache, tmp_path):
    features = tmp_path / "synthetic_unit_test_features"
    features.mkdir()
    np.savez_compressed(features / "clean.npz", **synthetic_cache)
    config = TrainingConfig(max_epochs=2, patience=1, batch_size=2, projection_dim=16, hidden_dim=8, augmentations=(), threads=2)
    methods = ["v", "t", "s", "late", "gated", "embrace"]
    records = train_all(features, tmp_path / "runs", methods, [42], config)
    assert len(records) == len(methods)
    assert all(record["test_used_for_selection"] is False for record in records)
    aggregate = evaluate_all(features, tmp_path / "runs", tmp_path / "evaluation", methods, [42], batch_size=2, threads=2, selected_conditions=["clean", "missing_s", "temporal_mismatch_zero", "temporal_mismatch_p1"], benchmark=False)
    assert aggregate["methods"]["v"]["conditions"]["missing_s"]["macro_f1"]["n"] == 0
    assert aggregate["methods"]["late"]["conditions"]["clean"]["macro_f1"]["n"] == 1
    with np.load(tmp_path / "evaluation/gated/seed_42/temporal_mismatch_p1.npz", allow_pickle=False) as predictions:
        assert predictions["probabilities"].shape == (2, 8)
        assert predictions["weights"].shape == (2, 12, 3)
        np.testing.assert_array_equal(predictions["ids"], synthetic_cache["ids"][6:])
