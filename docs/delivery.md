# Repository contents and private deliverables

The GitHub repository contains the reproducible experiment: source, pinned data manifests, existing documentation and generic report sources, experimental figures, a compact real-data demo, all 36 selected checkpoints, training logs, validation predictions, 1,221 main/ablation held-out prediction pairs, and three first-frame diagnostic pairs. Clean-preview evidence and the independent output audit are retained.

Personal reports, presentations, previews and complete personal submission ZIPs are kept separately. The repository packaging command excludes `delivery/`, `docs/build/`, `docs/build_probe/`, private directories, local metadata overrides and presentation binaries. Excluding the report build directory also removes extracted report text, auxiliary files, compilation logs and build receipts. This cleanup changes the current branch and does not rewrite Git history or change repository visibility.

Raw MP4/CSV files, full prepared samples, full feature caches, virtual environments and temporary build runtimes are excluded. `results/features_extraction.json` retains the original encoder provenance and every cache's size, SHA-256 and measured extraction time. Packaging refuses to overwrite that frozen receipt with a different current feature receipt. The pinned download and preprocessing commands remain in `README.md`.

## Compact real-data demo

`demo/clean.npz` contains one example per class: the first test row for that class in the frozen clean-cache order. Predictions do not influence selection. The examples are UsbPlug_76, PullDrawer_8, PourWater_9, Stir_14, WipeBoard_33, Hammer_3, Unzip_2 and SqueezeToothpaste_8. `demo/selection.json` records their source rows and hashes. `demo/gated_seed42.pt` is byte-identical to the saved best gated seed-42 checkpoint and preserves its training-only standardizer.

After installing the documented Python dependencies, run:

```bash
python scripts/demo.py
python scripts/demo.py --modalities ts
python scripts/demo.py --id PullDrawer_8 --modalities ts
```

The demo does not download the dataset or image-encoder weights. `demo/verification.json` records actual VTS and TS inference for all eight examples and agreement with the formal predictions. The predetermined PullDrawer_8 example becomes a Hammer prediction when V is missing; it is retained. These examples demonstrate inference behavior and are not a separate performance estimate.

## Verify and reconstruct GitHub evidence

The independently readable `evidence_part_*.zip` archives are each strictly below 22,000,000 bytes. They contain only the 2,742 original experimental files under `results/`. The 15 report-build files formerly bundled in part 01 are excluded; every experimental file retains its original bytes and SHA-256. Parts 02–10 remain byte-identical to the original release.

From the repository root, run:

```bash
python scripts/verify_delivery.py
python scripts/unpack_evidence.py
python scripts/verify_delivery.py --mode files
```

These commands use only the Python standard library. The first verifies the archive bytes, each member, the source snapshot and archive-backed coverage. Reconstruction verifies the entire shard set before writing, rejects unsafe paths or differing existing files, and reuses byte-identical files. The last command verifies the actual reconstructed files.

`evidence_manifest.json` identifies every archive and experimental member by size and SHA-256. `delivery_manifest.json` now has `scope="github_repository"` and no required personal deliverables. It lists repository files and all restored evidence, so verification works without `delivery/` or `docs/build/`. Records shared between the repository and evidence manifests must agree exactly.

`dist/freetacman-fusion-source.zip` contains source, fixed manifests, existing report sources and experimental graphics, with its own `source_manifest.json`. It excludes trained weights, prediction evidence, demo arrays and personal deliverables; the separate repository demo and evidence archives supply pretrained inference and experiment results.

## Prepare future repository uploads

Restore the evidence first, retain the neutral metadata template, then run:

```bash
python scripts/package_delivery.py github --output dist/github
```

The output directory must be empty. The command checks frozen experiment-source hashes and the required checkpoint/prediction counts, builds results-only evidence, refreshes the repository/source manifests and source snapshot, and stages only approved repository files. It never calls demo preparation, performs model inference or finalizes personal report files. Unchanged evidence partitions are reused so unrelated archives keep their hashes.

Upload only the contents of the staging directory. Its sibling `github_upload_manifest.json` records every staged path, size and SHA-256 for verification. Both `.gitignore` and the packaging filter exclude local personal outputs, but `.gitignore` cannot restrict manual web uploads. The staging directory is therefore also the source for browser uploads.

The tracked `configs/submission_metadata.json` is an unfilled template. The GitHub command rejects populated names, student identifiers, affiliations or personal contributions in it. Keep filled metadata and personalized report or slide sources in a separate private working copy; this repository update does not upload those materials.

## Private submission workflow

The existing `finalize` command remains available only for a separate private working copy after report and presentation generation. It produces the full personal submission archive and a matching private manifest. Do not upload that archive or copy its private manifest over the repository manifest.

To verify an existing private submission ZIP without publishing it:

```bash
python scripts/verify_delivery.py --mode submission --submission /private/path/freetacman-fusion-submission.zip
```

When run from a GitHub-scoped repository, explicit submission verification checks the archive's embedded private manifest; it does not compare it with the intentionally different repository manifest. A private package still uses strict external-manifest equality when verified from its own extracted directory. Automatic repository verification does not require a private ZIP or private checksum ledger.
