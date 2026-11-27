#!/usr/bin/env python3
"""Guarded current-task orchestration for the declared real-data experiments.

This process waits for verified feature receipts, runs the fixed experiment
sequence, and records actual subprocess outcomes. It does not tune on test data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONDITIONS = ("clean", "v_noise_005", "t_noise_005", "v_occ_030", "t_occ_030")
ALL_CONDITIONS = ("clean", "v_noise_002", "v_noise_005", "v_noise_010", "t_noise_002", "t_noise_005", "t_noise_010", "v_occ_010", "v_occ_030", "v_occ_050", "t_occ_010", "t_occ_030", "t_occ_050")
FROZEN_SOURCE_FILES = ("src/freetacman_fusion/models.py", "src/freetacman_fusion/training.py", "src/freetacman_fusion/evaluation.py", "scripts/train.py", "scripts/evaluate.py", "third_party/embracenet/embracenet_pytorch/embracenet.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def wait_for_features(features: Path, manifest: Path, conditions: tuple[str, ...], expected_samples: int, poll_seconds: float, status_path: Path, state: dict) -> dict:
    split_hash = sha256(manifest)
    previous_available = None
    while True:
        receipt_path = features / "extraction.json"
        try:
            receipt = json.loads(receipt_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            receipt = None
        available = [] if receipt is None else [name for name in conditions if name in receipt.get("conditions", {}) and (features / f"{name}.npz").is_file()]
        state.update(updated_at_utc=utc_now(), required_conditions=list(conditions), ready_conditions=available)
        write_json(status_path, state)
        if available != previous_available:
            print(f"{utc_now()} waiting for verified features: {len(available)}/{len(conditions)} finalized", flush=True)
            previous_available = available
        if len(available) == len(conditions):
            if receipt.get("samples") != expected_samples or receipt.get("split_sha256") != split_hash:
                raise ValueError("Feature receipt sample count or frozen split hash does not match the declared experiment")
            for name in conditions:
                actual = sha256(features / f"{name}.npz")
                if actual != receipt["conditions"][name]["sha256"]:
                    raise ValueError(f"Feature cache checksum differs from its finalized receipt: {name}")
            return receipt
        time.sleep(poll_seconds)


def verify_frozen_sources(expected: dict[str, str]) -> None:
    changed = [name for name, digest in expected.items() if sha256(ROOT / name) != digest]
    if changed:
        raise RuntimeError(f"Formal experiment source changed after orchestration started: {changed}")


def run_phase(name: str, command: list[str], log_path: Path, status_path: Path, state: dict, frozen_sources: dict[str, str]) -> None:
    verify_frozen_sources(frozen_sources)
    state.update(stage=name, updated_at_utc=utc_now(), command=command, log=str(log_path.relative_to(ROOT)))
    write_json(status_path, state)
    started = time.perf_counter()
    print(f"{utc_now()} starting {name}; log={log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as output:
        output.write(f"\n=== {name} {utc_now()} ===\n")
        output.flush()
        process = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - started
    state.setdefault("completed_phases", []).append({"name": name, "returncode": process.returncode, "seconds": elapsed, "finished_at_utc": utc_now(), "log": str(log_path.relative_to(ROOT))})
    write_json(status_path, state)
    if process.returncode:
        raise RuntimeError(f"{name} failed with exit code {process.returncode}; inspect {log_path}")
    verify_frozen_sources(frozen_sources)
    print(f"{utc_now()} completed {name} in {elapsed:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/features")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.json")
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--expected-samples", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=20.0)
    args = parser.parse_args()
    if not 0 < args.poll_seconds <= 30:
        parser.error("Polling interval must be positive and at most 30 seconds")
    results_root = ROOT / "results"
    results_root.mkdir(exist_ok=True)
    status_path = results_root / "formal_orchestration.json"
    frozen_sources = {name: sha256(ROOT / name) for name in FROZEN_SOURCE_FILES}
    state = {"stage": "waiting_training_features", "started_at_utc": utc_now(), "updated_at_utc": utc_now(), "source_sha256": frozen_sources, "expected_samples": args.expected_samples, "seeds": [42, 43, 44], "threads": args.threads, "test_driven_tuning": False, "completed_phases": []}
    try:
        receipt = wait_for_features(args.features, args.manifest, TRAIN_CONDITIONS, args.expected_samples, args.poll_seconds, status_path, state)
        state["training_feature_receipt"] = {name: receipt["conditions"][name] for name in TRAIN_CONDITIONS}
        common_train = [sys.executable, str(ROOT / "scripts/train.py"), "--features", str(args.features), "--output", str(args.runs), "--seeds", "42", "43", "44", "--threads", str(args.threads)]
        run_phase("main_and_ablation_training", [*common_train, "--methods", "all"], results_root / "formal_training.log", status_path, state, frozen_sources)
        run_phase("first_frame_training", [*common_train, "--methods", "v_first_frame"], results_root / "first_frame_training.log", status_path, state, frozen_sources)
        state["stage"] = "waiting_evaluation_features"
        receipt = wait_for_features(args.features, args.manifest, ALL_CONDITIONS, args.expected_samples, args.poll_seconds, status_path, state)
        state["evaluation_feature_receipt"] = {name: receipt["conditions"][name] for name in ALL_CONDITIONS}
        common_eval = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--features", str(args.features), "--runs", str(args.runs), "--seeds", "42", "43", "44", "--threads", str(args.threads)]
        run_phase("full_held_out_evaluation", [*common_eval, "--methods", "all", "--output", str(args.evaluation)], results_root / "formal_evaluation.log", status_path, state, frozen_sources)
        run_phase("first_frame_clean_evaluation", [*common_eval, "--methods", "v_first_frame", "--conditions", "clean", "--output", str(results_root / "first_frame_diagnostic"), "--no-benchmark"], results_root / "first_frame_evaluation.log", status_path, state, frozen_sources)
        state.update(stage="complete", finished_at_utc=utc_now(), updated_at_utc=utc_now())
        write_json(status_path, state)
        print(f"{utc_now()} all fixed experiments completed", flush=True)
        return 0
    except Exception as error:
        state.update(stage="failed", updated_at_utc=utc_now(), error=f"{type(error).__name__}: {error}")
        write_json(status_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
