#!/usr/bin/env python3
"""Verify and restore the complete GitHub evidence shard set."""

import argparse
import json
from pathlib import Path
import shutil
import zipfile

from verify_delivery import record_map, verify_evidence, verify_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    if not list(root.glob("evidence_part_*.zip")):
        raise SystemExit("No evidence_part_*.zip archives found. Full delivery archives already contain the original directories.")
    verify_evidence(root)
    manifest = json.loads((root / "evidence_manifest.json").read_text(encoding="utf-8"))
    records = record_map(manifest["files"])
    for name, record in records.items():
        target = root / name
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe existing extraction path: {name}")
        if target.exists() or target.is_symlink():
            verify_file(target, record)
    restored = 0
    reused = 0
    for item in manifest["archives"]:
        with zipfile.ZipFile(root / item["path"]) as source:
            for member in source.infolist():
                target = root / member.filename
                if target.exists():
                    reused += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".restore.tmp")
                with source.open(member) as incoming, temporary.open("wb") as destination:
                    shutil.copyfileobj(incoming, destination)
                verify_file(temporary, records[member.filename])
                temporary.replace(target)
                restored += 1
        print(f"Verified and restored {item['path']}")
    print(f"Complete: {restored} files restored, {reused} byte-identical existing files reused.")


if __name__ == "__main__":
    main()
