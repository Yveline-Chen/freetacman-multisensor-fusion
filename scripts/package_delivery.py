#!/usr/bin/env python3
"""Prepare experimental evidence and separate repository snapshots from private deliverables."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

from verify_delivery import SOURCE_NAME, SUBMISSION_NAME, sha256, verify_evidence, verify_file, verify_files, verify_snapshot, verify_submission


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_LIMIT = 22_000_000
PART_TARGET = 20_500_000
TOP_DIRECTORIES = ("src", "scripts", "configs", "manifests", "docs", "third_party", "tests", "demo", "artifacts", "results", "delivery", ".github")
TOP_FILES = ("README.md", "requirements.txt", "pyproject.toml", "LICENSE", ".gitignore")
IGNORED_PARTS = {"__pycache__", ".pytest_cache", "node_modules", "build_probe", "qa"}
PRIVATE_OUTPUT_PREFIXES = ("delivery/", "docs/build/", "docs/build_probe/", "private/", "docs/private/")
PRIVATE_DELIVERABLE_NAMES = {"FreeTacMan_Multisensor_Report.pdf", "FreeTacMan_Multisensor_Presentation.pdf"}
PUBLIC_DIRECTORIES = tuple(name for name in TOP_DIRECTORIES if name not in ("results", "delivery"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_record(path: Path, root: Path = ROOT) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Only regular files can be packaged: {path}")
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def included(path: Path, root: Path = ROOT) -> bool:
    relative = path.relative_to(root)
    temporary_report_image = relative.as_posix().startswith("docs/build/") and path.suffix.lower() in (".png", ".jpg", ".jpeg")
    return path.is_file() and not temporary_report_image and not any(part in IGNORED_PARTS for part in relative.parts) and not relative.name.endswith((".pyc", ".tmp", ".lock"))


def repository_included(path: Path, root: Path = ROOT) -> bool:
    relative = path.relative_to(root).as_posix()
    return included(path, root) and not relative.startswith(PRIVATE_OUTPUT_PREFIXES) and path.name not in PRIVATE_DELIVERABLE_NAMES and path.suffix.lower() not in (".ppt", ".pptx") and ".local." not in path.name


def check_formal_outputs(root: Path) -> dict:
    state = json.loads((root / "results/formal_orchestration.json").read_text(encoding="utf-8"))
    if state["stage"] != "complete":
        raise ValueError("Formal orchestration has not completed")
    for name, digest in state["source_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Frozen experiment source changed: {name}")
    checkpoints = sorted((root / "results/runs").glob("*/seed_*/best.pt"))
    evaluation = sorted((root / "results/evaluation").glob("*/seed_*/*.npz"))
    diagnostic = sorted((root / "results/first_frame_diagnostic").glob("*/seed_*/*.npz"))
    if (len(checkpoints), len(evaluation), len(diagnostic)) != (36, 1221, 3):
        raise ValueError(f"Incomplete evidence: {len(checkpoints)} checkpoints, {len(evaluation)} formal and {len(diagnostic)} diagnostic predictions")
    for path in [*evaluation, *diagnostic]:
        if not path.with_suffix(".json").is_file():
            raise ValueError(f"Prediction JSON is absent: {path}")
    return {"checkpoints": 36, "formal_prediction_pairs": 1221, "diagnostic_prediction_pairs": 3, "all_prediction_pairs": 1224, "formal_source_sha256": state["source_sha256"]}


def prepare_demo(root: Path) -> dict:
    import numpy as np

    sys.path.insert(0, str(root / "src"))
    from freetacman_fusion.evaluation import Condition, apply_condition
    from freetacman_fusion.training import LABEL_NAMES, load_cache, load_checkpoint, predict, seed_everything

    source_path = root / "data/features/clean.npz"
    receipt_path = root / "data/features/extraction.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if sha256(source_path) != receipt["conditions"]["clean"]["sha256"]:
        raise ValueError("Clean feature cache differs from its frozen extraction receipt")
    manifest_path = root / "manifests/splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arrays = load_cache(source_path)
    if arrays["ids"].tolist() != [row["demo_id"] for row in manifest["demos"]]:
        raise ValueError("Clean cache order differs from the frozen source manifest")
    for index, row in enumerate(manifest["demos"]):
        if int(arrays["labels"][index]) != row["label"] or str(arrays["split"][index]) != row["split"]:
            raise ValueError(f"Cache label or split differs for {row['demo_id']}")
    selected = np.asarray([int(np.flatnonzero((arrays["split"] == "test") & (arrays["labels"] == label))[0]) for label in range(len(LABEL_NAMES))])
    subset = {name: value[selected].copy() for name, value in arrays.items()}
    demo = root / "demo"
    demo.mkdir(exist_ok=True)
    with (demo / "clean.npz.tmp").open("wb") as destination:
        np.savez_compressed(destination, **subset)
    (demo / "clean.npz.tmp").replace(demo / "clean.npz")
    original_checkpoint = root / "results/runs/gated/seed_42/best.pt"
    shutil.copyfile(original_checkpoint, demo / "gated_seed42.pt")
    if sha256(original_checkpoint) != sha256(demo / "gated_seed42.pt"):
        raise ValueError("Copied demo checkpoint is not byte-identical")
    shutil.copyfile(receipt_path, root / "results/features_extraction.json")
    seed_everything(42, 2)
    model, standardizer, checkpoint = load_checkpoint(demo / "gated_seed42.pt")
    if model.method != "gated" or checkpoint["metadata"]["seed"] != 42:
        raise ValueError("Demo checkpoint is not gated seed 42")
    checks = {}
    for name, modalities, condition_name in (("vts", (0, 1, 2), "clean"), ("ts", (1, 2), "missing_ts")):
        transformed = apply_condition(subset, Condition("demo", "demo", subset=modalities))
        prediction = predict(model, standardizer, transformed, np.arange(8), batch_size=1, sampling_seed=100042)
        if not prediction["valid"].all() or not np.isfinite(prediction["probabilities"]).all():
            raise ValueError(f"Invalid {name} demo output")
        if not np.allclose(prediction["probabilities"].sum(axis=1), 1, atol=1e-6):
            raise ValueError(f"Demo probabilities do not normalize: {name}")
        if not np.allclose(prediction["weights"].sum(axis=-1), 1, atol=1e-6):
            raise ValueError(f"Demo weights do not normalize: {name}")
        if name == "ts" and np.count_nonzero(prediction["weights"][:, :, 0]):
            raise ValueError("Absent V has nonzero demo weight")
        formal_path = root / "results/evaluation/gated/seed_42" / f"{condition_name}.npz"
        with np.load(formal_path, allow_pickle=False) as formal:
            formal_indices = [formal["ids"].astype(str).tolist().index(value) for value in subset["ids"].astype(str)]
            max_difference = float(np.max(np.abs(prediction["probabilities"] - formal["probabilities"][formal_indices])))
            if max_difference > 2e-6:
                raise ValueError(f"Demo differs from formal evaluation: {name}, {max_difference}")
        checks[name] = {"valid_examples": 8, "formal_prediction_sha256": sha256(formal_path), "max_absolute_probability_difference_from_formal": max_difference, "rows": [{"demo_id": str(subset["ids"][i]), "true_class": LABEL_NAMES[int(subset["labels"][i])], "predicted_class": LABEL_NAMES[int(prediction["probabilities"][i].argmax())], "probabilities": prediction["probabilities"][i].tolist(), "mean_weights_v_t_s": prediction["weights"][i].mean(axis=0).tolist(), "sequence_weights_v_t_s": prediction["weights"][i].tolist()} for i in range(8)]}
    selection = {"created_at_utc": utc_now(), "selection_rule": "For each class in the fixed label order, select its first test row in the frozen clean-feature cache order; no predictions enter selection.", "prediction_independent": True, "source_feature_path": "data/features/clean.npz", "source_feature_sha256": sha256(source_path), "split_sha256": sha256(manifest_path), "dataset_revision": manifest["revision"], "labels": list(LABEL_NAMES), "rows": [{"demo_id": str(arrays["ids"][index]), "label": int(arrays["labels"][index]), "class": LABEL_NAMES[int(arrays["labels"][index])], "split": "test", "source_cache_row_zero_based": int(index), "source_signature": manifest["demos"][int(index)]["source_signature"]} for index in selected], "demo_feature": file_record(demo / "clean.npz", root), "checkpoint": file_record(demo / "gated_seed42.pt", root), "original_checkpoint": file_record(original_checkpoint, root), "interpretation": "Eight deterministic real held-out examples for cached-feature inference. They are not an independent evaluation or a representative success-rate sample. Raw sensor data and the image encoder are not bundled."}
    write_json(demo / "selection.json", selection)
    write_json(demo / "verification.json", {"status": "ok", "checks": checks, "selection_sha256": sha256(demo / "selection.json"), "cached_features_only": True})
    print(f"Prepared demo: {subset['ids'].tolist()}", flush=True)
    return selection


def write_zip(path: Path, files: list[dict], root: Path, *, prefix: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for record in files:
            source_path = root / record["path"]
            info = zipfile.ZipInfo(prefix + record["path"], date_time=(2026, 11, 27, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info._compresslevel = 6
            digest = hashlib.sha256()
            size = 0
            with source_path.open("rb") as source, archive.open(info, "w", force_zip64=True) as destination:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
                    destination.write(block)
            if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError(f"File changed while packaging: {record['path']}")
    temporary.replace(path)


def build_evidence(root: Path, *, frozen: bool = False) -> dict:
    counts = check_formal_outputs(root)
    receipt = root / "data/features/extraction.json"
    if receipt.exists():
        saved_receipt = root / "results/features_extraction.json"
        if saved_receipt.exists() and sha256(receipt) != sha256(saved_receipt):
            raise ValueError("The current feature receipt differs from frozen experiment evidence; packaging cannot replace it")
        if not saved_receipt.exists():
            shutil.copyfile(receipt, saved_receipt)
    # Personal report builds, including extracted report text, are never experimental evidence.
    evidence_paths = [path for path in (root / "results").rglob("*") if included(path, root)]
    files = [file_record(path, root) for path in sorted(evidence_paths)]
    groups = []
    current = []
    size = 0
    for record in files:
        cost = record["bytes"] + 256 + 2 * len(record["path"].encode("utf-8"))
        if cost >= PART_TARGET:
            raise ValueError(f"Evidence file too large for the conservative shard target: {record['path']}")
        if current and size + cost > PART_TARGET:
            groups.append(current)
            current = []
            size = 0
        current.append(record)
        size += cost
    if current:
        groups.append(current)
    previous = None
    previous_path = root / "evidence_manifest.json"
    if previous_path.exists():
        verify_evidence(root)
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        previous_files = {item["path"]: item for item in previous["files"]}
        current_files = {item["path"]: item for item in files}
        if all(previous_files.get(name) == record for name, record in current_files.items()):
            # Retain existing partitions when removing non-experimental files. This avoids
            # rewriting unaffected archives and makes their byte identity independently clear.
            groups = [[current_files[name] for name in archive["members"] if name in current_files] for archive in previous["archives"]]
            groups = [group for group in groups if group]
    archives = []
    for index, group in enumerate(groups, 1):
        path = root / f"evidence_part_{index:02d}.zip"
        old_archive = next((item for item in previous["archives"] if item["path"] == path.name), None) if previous else None
        group_names = [record["path"] for record in group]
        if old_archive is None or old_archive["members"] != group_names or any(previous_files[name] != record for name, record in zip(group_names, group)):
            write_zip(path, group, root)
        archive = file_record(path, root)
        if archive["bytes"] >= ARCHIVE_LIMIT:
            raise ValueError(f"Evidence shard exceeds strict 22 MB limit: {path}")
        archive["members"] = [record["path"] for record in group]
        archives.append(archive)
        print(f"Built {path.name}: {archive['bytes']:,} bytes, {len(group)} files", flush=True)
    expected = {item["path"] for item in archives}
    for previous in root.glob("evidence_part_*.zip"):
        if previous.name not in expected:
            previous.unlink()
    manifest = {"format_version": 1, "build_status": "frozen" if frozen else "candidate", "created_at_utc": utc_now(), "archive_limit_bytes": ARCHIVE_LIMIT, "archive_size_rule": "Every complete ZIP is strictly below 22,000,000 bytes, including ZIP metadata.", "reconstruction": "From the repository root, run python scripts/verify_delivery.py --mode evidence, then python scripts/unpack_evidence.py. Every archive preserves original results/ paths. Personal report and presentation outputs, extracted text, and report build records are excluded.", "counts": counts, "archives": archives, "files": files, "excluded": ["delivery/", "docs/build/", "docs/build_probe/", "personal report and presentation outputs", "data/raw", "data/samples", "data/features/*.npz", "data/features_pilot", "temporary QA images", ".venv", "node_modules"]}
    manifest["scope"] = "experimental_results"
    write_json(root / "evidence_manifest.json", manifest)
    verify_evidence(root)
    return manifest


def package_repository(root: Path, output: Path) -> dict:
    """Stage only repository files; never run private finalization or model inference."""
    output = output.resolve()
    if output == root or root.is_relative_to(output):
        raise ValueError("Repository staging must not replace the project or an ancestor")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty staging directory: {output}")
    metadata_path = root / "configs/submission_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(author.get(key) for author in metadata.get("authors", []) for key in ("name", "student_id", "affiliation", "verified_contribution")):
            raise ValueError("Keep populated personal submission metadata in a private copy; repository metadata must remain a blank template")
    evidence = build_evidence(root, frozen=True)
    paths = [root / name for name in TOP_FILES if (root / name).is_file()]
    for directory in PUBLIC_DIRECTORIES:
        paths.extend(path for path in (root / directory).rglob("*") if repository_included(path, root))
    public_files = [file_record(path, root) for path in sorted(set(paths))]
    source_files = [record for record in public_files if not record["path"].startswith("demo/")]
    source_files.extend(record for record in evidence["files"] if record["path"].startswith("results/figures/"))
    source_files.sort(key=lambda record: record["path"])
    source_digest = hashlib.sha256(json.dumps(source_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_manifest = {"format_version": 1, "frozen_at_utc": utc_now(), "source_snapshot_sha256": source_digest, "files": source_files, "scope": "Repository source, fixed data manifests, existing documentation/report sources, third-party sources, tests and experimental figures. Personal deliverables and report builds are excluded."}
    write_json(root / "source_manifest.json", source_manifest)
    source_output = root / "dist" / SOURCE_NAME
    write_zip(source_output, [*source_files, file_record(root / "source_manifest.json", root)], root, prefix="freetacman-fusion/")
    if source_output.stat().st_size >= 25_000_000:
        raise ValueError("Source snapshot exceeds the 25 MB GitHub upload target")
    files = sorted([*public_files, *evidence["files"], file_record(root / "evidence_manifest.json", root), file_record(root / "source_manifest.json", root)], key=lambda record: record["path"])
    manifest = {"format_version": 1, "frozen_at_utc": utc_now(), "project": "FreeTacMan multisensor fusion", "scope": "github_repository", "archive_prefix": "freetacman-fusion/", "source_snapshot_sha256": source_digest, "counts": evidence["counts"], "required_deliverables": {}, "files": files, "total_files_without_this_manifest": len(files), "total_uncompressed_bytes_without_this_manifest": sum(record["bytes"] for record in files), "excluded": {"personal_deliverables": "Reports, presentations and previews are kept separately; delivery/ is not included.", "report_builds": "docs/build/ and docs/build_probe/ are excluded, including extracted report text and build records.", "private_submission": "The full personal submission ZIP is not staged for GitHub.", "raw_data_and_caches": "Reproduce from the pinned data manifests and extraction receipt; only the small real demo is included."}, "reproduction": {"verify_repository": "python scripts/verify_delivery.py", "restore_evidence": "python scripts/unpack_evidence.py", "verify_extracted": "python scripts/verify_delivery.py --mode files", "demo": "python scripts/demo.py"}}
    write_json(root / "delivery_manifest.json", manifest)
    upload_files = [*public_files, file_record(root / "evidence_manifest.json", root), file_record(root / "source_manifest.json", root), file_record(root / "delivery_manifest.json", root), file_record(source_output, root), *[file_record(root / archive["path"], root) for archive in evidence["archives"]]]
    output.mkdir(parents=True, exist_ok=True)
    for record in upload_files:
        destination = output / record["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / record["path"], destination)
        verify_file(destination, record)
    verification = {"evidence": verify_evidence(output), "source": verify_snapshot(output / "dist" / SOURCE_NAME, "source_manifest.json", output / "source_manifest.json"), "files": verify_files(output, archive_backed=True)}
    receipt = {"status": "verified", "scope": "github_repository", "output": str(output), "source_snapshot_sha256": source_digest, "files": upload_files, "verification": verification}
    write_json(output.parent / (output.name + "_upload_manifest.json"), receipt)
    print(json.dumps({"staging": str(output), "upload_files": len(upload_files), "experimental_evidence_files": len(evidence["files"]), "status": "verified"}, indent=2), flush=True)
    return manifest


def finalize(root: Path, *, report: Path, slides: Path) -> dict:
    for path in (report, slides):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Final report or presentation is absent: {path}")
        if not path.resolve().is_relative_to(root):
            raise ValueError("Final report and slides must be inside the project")
    if not (root / "demo/verification.json").exists():
        prepare_demo(root)
    selection = json.loads((root / "demo/selection.json").read_text(encoding="utf-8"))
    demo_verification = json.loads((root / "demo/verification.json").read_text(encoding="utf-8"))
    if demo_verification["selection_sha256"] != sha256(root / "demo/selection.json"):
        raise ValueError("Demo selection changed after verification")
    for key in ("demo_feature", "checkpoint", "original_checkpoint"):
        verify_file(root / selection[key]["path"], selection[key])
    evidence = build_evidence(root, frozen=True)
    paths = [root / name for name in TOP_FILES if (root / name).is_file()]
    for directory in TOP_DIRECTORIES:
        paths.extend(path for path in (root / directory).rglob("*") if included(path, root))
    paths.append(root / "evidence_manifest.json")
    files = [file_record(path, root) for path in sorted(set(paths))]
    names = {item["path"] for item in files}
    for required in (report, slides):
        if required.relative_to(root).as_posix() not in names:
            raise ValueError(f"Required final deliverable was excluded: {required}")
    source_files = [item for item in files if ((item["path"].split("/")[0] in ("src", "scripts", "configs", "manifests", "tests", "docs", "third_party", "artifacts", ".github") and not item["path"].startswith("docs/build/")) or item["path"].startswith("results/figures/") or item["path"] in TOP_FILES)]
    source_digest = hashlib.sha256(json.dumps(source_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_manifest = {"format_version": 1, "frozen_at_utc": utc_now(), "source_snapshot_sha256": source_digest, "files": source_files, "scope": "Source code, fixed data manifests, documentation/report sources, third-party sources, tests, and figure assets. Trained weights, prediction evidence, demo arrays, final PDF/PPT, raw data, and full caches are distributed separately in the complete submission or evidence packages."}
    write_json(root / "source_manifest.json", source_manifest)
    source_output = root / "dist" / SOURCE_NAME
    write_zip(source_output, [*source_files, file_record(root / "source_manifest.json", root)], root, prefix="freetacman-fusion/")
    if source_output.stat().st_size >= 25_000_000:
        raise ValueError("Source snapshot exceeds the 25 MB GitHub upload target")
    files.append(file_record(root / "source_manifest.json", root))
    files.sort(key=lambda item: item["path"])
    manifest = {"format_version": 1, "frozen_at_utc": utc_now(), "project": "FreeTacMan multisensor fusion coursework", "archive_prefix": "freetacman-fusion/", "source_snapshot_sha256": source_digest, "counts": evidence["counts"], "required_deliverables": {"report": report.relative_to(root).as_posix(), "presentation": slides.relative_to(root).as_posix()}, "files": files, "total_files_without_this_manifest": len(files), "total_uncompressed_bytes_without_this_manifest": sum(item["bytes"] for item in files), "excluded": {"raw_data": "Reproduce from pinned source URLs and source SHA-256 values in manifests/splits.json; original MP4/CSV files are excluded.", "prepared_samples": "Reproduce with scripts/prepare_data.py prepare; 640 full sampled-image NPZs are excluded.", "feature_cache": "Reproduce with scripts/extract_features.py; only the eight-row real demo and the complete extraction receipt are bundled.", "environment": "Virtual environments, package installations, temporary QA renders, and build runtimes are excluded.", "duplicate_evidence_archives": "Evidence ZIP shards are distributed separately for GitHub. This ZIP contains the complete original evidence directories instead of duplicated shard bytes."}, "reproduction": {"verify_extracted": "python scripts/verify_delivery.py --mode files", "demo": "python scripts/demo.py", "vision_missing_demo": "python scripts/demo.py --modalities ts", "results": "See README.md for pinned data download, feature extraction, training, evaluation, and report commands."}}
    write_json(root / "delivery_manifest.json", manifest)
    output = root / "dist" / SUBMISSION_NAME
    write_zip(output, [*files, file_record(root / "delivery_manifest.json", root)], root, prefix="freetacman-fusion/")
    ledger_paths = [output, source_output, root / "delivery_manifest.json", root / "source_manifest.json", root / "evidence_manifest.json", *[root / item["path"] for item in evidence["archives"]]]
    (root / "dist/SHA256SUMS").write_text("".join(f"{sha256(path)}  {path.relative_to(root).as_posix()}\n" for path in ledger_paths), encoding="utf-8")
    verification = {"status": "ok", "created_at_utc": utc_now(), "evidence": verify_evidence(root), "source": verify_snapshot(source_output, "source_manifest.json", root / "source_manifest.json"), "submission": verify_submission(output, root / "delivery_manifest.json"), "files": verify_files(root)}
    write_json(root / "dist/verification.json", verification)
    print(json.dumps({"submission": file_record(output, root), "files": len(files) + 1, "evidence_archives": len(evidence["archives"]), "status": "verified"}, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-demo", "evidence", "github", "finalize"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="Empty repository staging directory for the github command (default: dist/github)")
    parser.add_argument("--report", type=Path, default=Path("delivery/FreeTacMan_Multisensor_Report.pdf"))
    parser.add_argument("--slides", type=Path, default=Path("delivery/FreeTacMan_Multisensor_Presentation.pptx"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare-demo":
        prepare_demo(root)
    elif args.command == "evidence":
        build_evidence(root)
    elif args.command == "github":
        package_repository(root, args.output or root / "dist/github")
    else:
        report = args.report if args.report.is_absolute() else root / args.report
        slides = args.slides if args.slides.is_absolute() else root / args.slides
        finalize(root, report=report, slides=slides)


if __name__ == "__main__":
    main()
