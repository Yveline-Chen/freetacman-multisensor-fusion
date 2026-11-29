#!/usr/bin/env python3
"""Verify delivery ZIPs and reconstructed files using only the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_NAME = "freetacman-fusion-submission.zip"
SOURCE_NAME = "freetacman-fusion-source.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not name or not path.parts or "\\" in name or path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"Unsafe or noncanonical relative path: {name!r}")
    if path.parts and ":" in path.parts[0]:
        raise ValueError(f"Unsafe drive-like path: {name!r}")
    return path


def record_map(records: list[dict]) -> dict[str, dict]:
    result = {}
    for record in records:
        name = record["path"]
        safe_relative(name)
        if name in result:
            raise ValueError(f"Duplicate manifest path: {name}")
        if not isinstance(record.get("bytes"), int) or record["bytes"] < 0:
            raise ValueError(f"Invalid byte count for {name}")
        if len(record.get("sha256", "")) != 64:
            raise ValueError(f"Invalid SHA-256 for {name}")
        result[name] = record
    return result


def verify_file(path: Path, record: dict) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular file: {path}")
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"File size or SHA-256 mismatch: {path}")


def verify_zip(path: Path, records: list[dict], *, prefix: str = "") -> dict:
    expected = record_map(records)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate archive members: {path}")
        wanted = {prefix + name for name in expected}
        if set(names) != wanted:
            raise ValueError(f"Unexpected ZIP member set in {path}: missing={sorted(wanted-set(names))[:5]}, extra={sorted(set(names)-wanted)[:5]}")
        total = 0
        for member in members:
            safe_relative(member.filename)
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unexpected directory or symlink in {path}: {member.filename}")
            name = member.filename[len(prefix):]
            record = expected[name]
            if member.file_size != record["bytes"]:
                raise ValueError(f"Uncompressed size mismatch: {member.filename}")
            digest = hashlib.sha256()
            size = 0
            with archive.open(member) as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Member SHA-256 mismatch: {member.filename}")
            total += size
    return {"archive": str(path), "files": len(expected), "uncompressed_bytes": total, "bytes": path.stat().st_size, "sha256": sha256(path)}


def verify_evidence(root: Path) -> dict:
    manifest_path = root / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_files = record_map(manifest["files"])
    if manifest.get("scope") == "experimental_results" and any(not name.startswith("results/") for name in all_files):
        raise ValueError("Experimental evidence may contain only results/ files")
    seen = set()
    summaries = []
    declared_archives = []
    for item in manifest["archives"]:
        name = item["path"]
        safe_relative(name)
        declared_archives.append(name)
        archive = root / name
        verify_file(archive, item)
        if archive.stat().st_size >= manifest["archive_limit_bytes"]:
            raise ValueError(f"Evidence archive exceeds strict size limit: {name}")
        if len(item["members"]) != len(set(item["members"])):
            raise ValueError(f"Duplicate declared archive members: {name}")
        if seen.intersection(item["members"]):
            raise ValueError(f"Evidence members appear in multiple archives: {name}")
        if not set(item["members"]).issubset(all_files):
            raise ValueError(f"Archive declares unknown evidence members: {name}")
        summaries.append(verify_zip(archive, [all_files[x] for x in item["members"]]))
        seen.update(item["members"])
    if seen != set(all_files):
        raise ValueError("Evidence archives do not reconstruct the full evidence manifest")
    actual_archives = {path.name for path in root.glob("evidence_part_*.zip")}
    if actual_archives != set(declared_archives):
        raise ValueError("Unexpected or missing evidence shard files")
    return {"status": "ok", "archives": summaries, "files": len(seen), "uncompressed_bytes": sum(x["bytes"] for x in all_files.values())}


def verify_snapshot(path: Path, manifest_name: str, manifest_path: Path | None = None) -> dict:
    with zipfile.ZipFile(path) as archive:
        name = "freetacman-fusion/" + manifest_name
        raw = archive.read(name)
    manifest = json.loads(raw)
    if manifest_path is not None and manifest_path.read_bytes() != raw:
        raise ValueError("Submission and external delivery manifests differ")
    manifest_record = {"path": manifest_name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    summary = verify_zip(path, [*manifest["files"], manifest_record], prefix="freetacman-fusion/")
    summary["status"] = "ok"
    return summary


def verify_submission(path: Path, manifest_path: Path | None = None) -> dict:
    return verify_snapshot(path, "delivery_manifest.json", manifest_path)


def verify_files(root: Path, *, archive_backed: bool = False) -> dict:
    manifest = json.loads((root / "delivery_manifest.json").read_text(encoding="utf-8"))
    records = record_map(manifest["files"])
    if manifest.get("scope") == "github_repository":
        if manifest.get("required_deliverables"):
            raise ValueError("A repository manifest cannot require personal deliverables")
        if any(name.startswith(("delivery/", "docs/build/", "docs/build_probe/", "private/", "docs/private/")) or name.lower().endswith((".ppt", ".pptx")) or ".local." in Path(name).name for name in records):
            raise ValueError("A repository manifest contains private deliverable paths")
    archived = {}
    if archive_backed:
        evidence = json.loads((root / "evidence_manifest.json").read_text(encoding="utf-8"))
        archived = record_map(evidence["files"])
    checked = 0
    from_archive = 0
    for record in manifest["files"]:
        name = record["path"]
        safe_relative(name)
        path = root / name
        if not path.exists() and name in archived:
            if archived[name] != record:
                raise ValueError(f"Repository and evidence records differ: {name}")
            from_archive += 1
            continue
        verify_file(path, record)
        checked += 1
    return {"status": "ok", "files_on_disk": checked, "files_verified_in_evidence_archives": from_archive}


def verify_checksums(root: Path) -> dict:
    path = root / "dist/SHA256SUMS"
    if not path.exists():
        return {"status": "not_present"}
    checked = []
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        safe_relative(name)
        source = root / name
        if source.is_symlink() or not source.is_file() or sha256(source) != digest:
            raise ValueError(f"Checksum ledger mismatch: {name}")
        checked.append(name)
    return {"status": "ok", "files": checked}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("auto", "evidence", "submission", "files"), default="auto")
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    result = {"status": "ok", "mode": args.mode}
    manifest_path = root / "delivery_manifest.json"
    repository_scope = manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")).get("scope") == "github_repository"
    if args.mode in ("auto", "evidence") and (root / "evidence_manifest.json").exists():
        if args.mode == "evidence" or list(root.glob("evidence_part_*.zip")):
            result["evidence"] = verify_evidence(root)
    elif args.mode == "evidence":
        raise SystemExit("evidence_manifest.json is absent")
    submission = args.submission or root / "dist" / SUBMISSION_NAME
    if args.mode == "submission" or (args.mode == "auto" and not repository_scope and submission.exists()):
        result["submission"] = verify_submission(submission, None if repository_scope else manifest_path)
    source = root / "dist" / SOURCE_NAME
    if args.mode == "auto" and source.exists():
        result["source"] = verify_snapshot(source, "source_manifest.json", root / "source_manifest.json")
    if args.mode in ("auto", "files"):
        result["files"] = verify_files(root, archive_backed="evidence" in result)
    if args.mode == "auto" and not repository_scope:
        result["checksums"] = verify_checksums(root)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
