# Report build and result-fragment contract

`report.tex` builds the completed nine-page IEEEtran 10-point conference report. Actual three-seed evaluation, ablations, robustness tests, efficiency measurements and descriptive cases are incorporated through the generated fragments. The delivered PDF is `delivery/FreeTacMan_Multisensor_Report.pdf`; its final acceptance and visual-review receipts are in `docs/build/`. Author identities and contribution metadata remain explicitly unprovided. The fallback draft markers in the TeX source are safeguards for an incomplete future build and are absent from the delivered PDF.

## Generated files

The reporting scripts generate these files under `docs/generated/`:

- `report_macros.tex`: use `\renewcommand{\ReportBuildStatus}{}` only after results and verification are complete; override `\MeasuredAbstract`, `\hdim` if changed from 128, and `\RepositoryURL` with verified values. The measured abstract should report the main clean/robust result and the important qualification; do not add unmeasured gains.
- `results.tex`: the complete Results section body, using existing `\subsection` entries as needed. Include seven-method main results, missingness, noise/occlusion, 12-step temporal controls, combined conditions, ablations, efficiency and example/gate evidence. Suggested space: 2.3–2.8 pages.
- `discussion_findings.tex`: two or three result-specific paragraphs answering the research questions. General limitations are already in the main report.
- `conclusion.tex`: a concise final conclusion with actual observations and their scope.
- `author_metadata.tex`: derive metadata from the canonical `configs/submission_metadata.json` if names/affiliations/contributions are supplied. Override `\ReportAuthorNames`, `\ReportAuthorDetails` and `\TeamMetadataNote` as appropriate. Do not invent them. Until confirmed, the report displays Course project team / Author metadata to be completed. No author name is inferred. `scripts/build_report.py` always regenerates this fragment from the configuration before compilation; supplied nonempty names are rendered in `order`, and absent fields remain clearly unprovided.

Data/method text currently reflects the checked source files: pinned 640-demo split; camera3=V, camera1/2=T with no anatomical side assignment; relative 7-state input; 128-pixel encoder choice from the recorded CPU throughput pilot; quality statistics in `features.py`; projected dimension 128; default GRU hidden dimension 128; default augmentation subset and selection behavior in `training.py`. If the executed configuration differs, update the corresponding prose before final delivery.

## Figure filenames

The main report looks for `results/figures/dataset_examples.pdf` (or PNG) and `results/figures/architecture.pdf` (or PNG). These are two-column figures to preserve readable labels: examples at full text width and architecture at 80% of text width. The parent can use any other filenames in `generated/results.tex`. Prefer vector PDF for plots and sufficiently high-resolution PNG for actual camera examples. Wide multi-panel figures can use `figure*` at `\textwidth`.

All required figures are present in the delivered report. In an incomplete future build, absent figures would be visibly marked as draft slots. Do not replace a missing plot with illustrative numbers. Use the same actual plotted data for report and deck. Preserve captions that define seed uncertainty, units and temporal reference length.

## TeX runtime

The genuine IEEEtran 1.8b class and BibTeX style are stored under `third_party/ieee_template/`; the package README, full upstream ZIP and source/checksum receipt are retained there. Build from `docs/`, with those class/style files in the search path or copied unchanged into a temporary build directory. For a conventional complete TeX Live install:

```bash
cd docs
TEXINPUTS=../third_party/ieee_template//: BSTINPUTS=../third_party/ieee_template//: latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build report.tex
```

The current environment initially exposed TeX binaries without their package/format tree. The issue is resolved with an unprivileged runtime at `../tex-runtime/`: official Debian TeX Live 2022 package assets, URW base fonts, a locally generated XeLaTeX format and font maps. Source package URLs and hashes are recorded there. No system permissions or TeX security policy were changed. `scripts/build_report.py` automatically uses that runtime when present, or accepts `--tex-runtime PATH`; an ordinary complete XeLaTeX installation also works.

```bash
python scripts/build_report.py --allow-draft
# Regenerate the measured tables and figures, then build for delivery:
.venv/bin/python scripts/generate_report_results.py
python scripts/build_report.py --output delivery/FreeTacMan_Multisensor_Report.pdf
```

The final-mode build rejects absent result fragments, unresolved draft markers, missing glyphs, unresolved citations and a page count outside 8–9. It retains all build logs and extracted text under `docs/build/`. Visual inspection remains required; numerical build checks cannot prove that charts are legible.

With XeTeX, `\CJKText{...}` can render confirmed Chinese names using the installed Noto Serif CJK SC font via a native font declaration; no `xeCJK` or `ctex` package is needed for a short author block. Prefer XeTeX and visually verify any supplied Chinese names. The current author block is the neutral Course project team because names are unconfirmed.

## Final checks

1. Generated metrics and cited values agree with the actual result CSV/JSON files.
2. Data validation counts, source pin, model dimensions and training settings match executed artifacts.
3. No `Draft`, `pending`, unresolved citation, empty reference or missing figure remains except the explicitly unprovided team metadata note.
4. PDF has 8–9 substantive pages in genuine IEEE conference 10-point two-column layout, without manual font/margin reduction.
5. Every page is rendered and inspected for clipped text, illegible figures, floating empty space and missing glyphs.
6. The final report source, bibliography and generated fragments accompany the PDF in the delivery source package.

## Updating supplied author details

Edit `configs/submission_metadata.json`, filling each provided author `name`, `student_id`, `affiliation`, and `verified_contribution` without changing the user-first author order. Then run `python scripts/build_report.py --output delivery/FreeTacMan_Multisensor_Report.pdf`. The builder regenerates `docs/generated/author_metadata.tex`; no manual TeX author edit is needed. Only supplied contribution text is printed. Author details may alter pagination, so the 8–9-page gate and visual review still apply. The PPTX cover is separately editable.

The narrative findings describe the archived formal run, whose source hashes are recorded in `docs/generated/report_evidence.json`. The generator reads those results for tables and figures; any independently rerun experiment requires a fresh consistency review of the narrative before publication. The delivered report preserves negative results and was not used for post-test model selection.
