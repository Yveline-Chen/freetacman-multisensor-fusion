#!/usr/bin/env python3
"""Compile the genuine IEEE report, retaining logs and rejecting draft delivery.

An ordinary TeX Live installation with XeLaTeX/BibTeX is sufficient. In the
coursework execution environment, --tex-runtime points to an independently
downloaded user-space TeX package tree; no root/system package change is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def write_author_metadata(repo: Path, generated: Path) -> None:
    """Render only supplied metadata; never infer names or completed contributions."""
    metadata = json.loads((repo / "configs/submission_metadata.json").read_text(encoding="utf-8"))

    def latex(value: str) -> str:
        replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        escaped = "".join(replacements.get(char, char) for char in value)
        return r"\CJKText{" + escaped + "}" if any(ord(char) > 127 for char in value) else escaped

    authors = sorted(metadata.get("authors", []), key=lambda author: author.get("order", 999))
    supplied = [author for author in authors if isinstance(author.get("name"), str) and author["name"].strip()]
    names = ", ".join(latex(author["name"].strip()) for author in supplied) or "Course project team"
    details = []
    for author in supplied:
        parts = [str(author[field]).strip() for field in ("student_id", "affiliation") if author.get(field)]
        if parts:
            details.append(latex(author["name"].strip() + ": " + ", ".join(parts)))
    if not details:
        details = ["Multisensor Fusion Coursework"]
    if len(supplied) < len(authors):
        details.append("Author metadata to be completed")
    contributions = [latex(author["name"].strip() + ": " + str(author["verified_contribution"]).strip()) for author in supplied if author.get("verified_contribution")]
    if contributions:
        note = "Supplied contribution statement: " + "; ".join(contributions) + "."
    else:
        note = "Author identities, affiliations, student identifiers and verified contributions remain to be supplied by the project team before course submission."
    generated.mkdir(exist_ok=True)
    content = "% Generated from configs/submission_metadata.json by build_report.py.\n"
    content += r"\renewcommand{\ReportAuthorNames}{" + names + "}\n"
    content += r"\renewcommand{\ReportAuthorDetails}{" + r"\\".join(details) + "}\n"
    content += r"\renewcommand{\TeamMetadataNote}{" + note + "}\n"
    (generated / "author_metadata.tex").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-runtime", type=Path, default=None)
    parser.add_argument("--allow-draft", action="store_true", help="Allow missing results and omit the final 8–9-page acceptance gate.")
    parser.add_argument("--output", type=Path, default=None, help="Optional PDF copy destination after successful verification.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    docs = repo / "docs"
    build = docs / "build"
    build.mkdir(exist_ok=True)
    generated = docs / "generated"
    write_author_metadata(repo, generated)
    required = [generated / name for name in ("report_macros.tex", "results.tex", "discussion_findings.tex", "conclusion.tex")]
    if not args.allow_draft:
        missing = [str(path.relative_to(repo)) for path in required if not path.is_file() or not path.read_text(encoding="utf-8").strip()]
        if missing:
            raise SystemExit("Final report cannot be built without measured result fragments: " + ", ".join(missing))
        macros = (generated / "report_macros.tex").read_text(encoding="utf-8")
        if not re.search(r"\\renewcommand\s*\{\\ReportBuildStatus\}\s*\{\s*\}", macros):
            raise SystemExit("Final result macros must explicitly clear ReportBuildStatus after the evidence is complete.")

    env = os.environ.copy()
    runtime = args.tex_runtime
    if runtime is None and (repo.parent / "tex-runtime" / "environment.json").is_file():
        runtime = repo.parent / "tex-runtime"
    if runtime is not None:
        runtime = runtime.resolve()
        extra = json.loads((runtime / "environment.json").read_text(encoding="utf-8"))
        permitted = {"TEXMFCNF", "TEXMF", "TEXFORMATS", "TEXMFVAR", "TEXMFCONFIG", "TEXFONTMAPS", "T1FONTS"}
        if set(extra).difference(permitted):
            raise SystemExit("Portable TeX environment contains unexpected settings.")
        env.update({str(key): str(value) for key, value in extra.items()})
    vendor = repo / "third_party" / "ieee_template"
    env["TEXINPUTS"] = str(vendor) + os.pathsep + env.get("TEXINPUTS", "")
    env["BSTINPUTS"] = str(vendor) + os.pathsep + env.get("BSTINPUTS", "")
    env["BIBINPUTS"] = str(docs) + os.pathsep + env.get("BIBINPUTS", "")
    if not shutil.which("xelatex") or not shutil.which("bibtex"):
        raise SystemExit("XeLaTeX and BibTeX are required. Install a complete TeX Live or provide a user-space runtime.")

    tex_command = ["xelatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", str(build), "report.tex"]
    # Keep BibTeX output under a relative child directory: its normal
    # openout_any=p policy correctly rejects arbitrary absolute output paths.
    commands = [tex_command, ["bibtex", "build/report"], tex_command, tex_command]
    for index, command in enumerate(commands, start=1):
        completed = subprocess.run(command, cwd=docs, env=env, capture_output=True, text=True)
        log = build / f"build_step_{index}.log"
        log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise SystemExit(f"Report build step {index} failed. See {log}\n" + (completed.stdout + completed.stderr)[-3000:])
    pdf = build / "report.pdf"
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise SystemExit("Compiler did not create a nonempty PDF.")
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    if not match:
        raise SystemExit("Could not verify rendered PDF page count.")
    pages = int(match.group(1))
    text = subprocess.run(["pdftotext", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    (build / "report_text.txt").write_text(text, encoding="utf-8")
    final_log = (build / "report.log").read_text(encoding="utf-8", errors="replace")
    fatal_findings = []
    if "There were undefined references" in final_log or re.search(r"Citation .+ undefined", final_log):
        fatal_findings.append("unresolved references or citations")
    if "Missing character:" in final_log:
        fatal_findings.append("missing rendered character")
    if not args.allow_draft:
        if re.search(r"Overfull \\[hv]box", final_log):
            fatal_findings.append("overfull rendered box")
        if not 8 <= pages <= 9:
            fatal_findings.append(f"page count {pages}, expected 8–9")
        for marker in ("Draft evidence slot", "Draft figure slot", "Draft: measured-results", "no performance result is asserted in this draft", "Repository URL will be supplied"):
            if marker.lower() in text.lower():
                fatal_findings.append(f"unresolved delivery marker: {marker}")
    if fatal_findings:
        raise SystemExit("Report acceptance checks failed: " + "; ".join(fatal_findings))
    receipt = {
        "pdf": str(pdf.relative_to(repo)),
        "pages": pages,
        "bytes": pdf.stat().st_size,
        "engine": "XeLaTeX",
        "class": "IEEEtran 1.8b conference 10pt",
        "draft_allowed": args.allow_draft,
        "portable_runtime": str(runtime) if runtime else None,
        "visual_inspection_required": True,
    }
    if args.output:
        destination = args.output.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination != pdf:
            shutil.copy2(pdf, destination)
        receipt["copied_to"] = str(destination)
    (build / "build_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
