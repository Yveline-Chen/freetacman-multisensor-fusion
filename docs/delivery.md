# Delivery contents and integrity

The complete submission ZIP preserves the project under one `freetacman-fusion/` directory. It includes source, fixed data manifests, documentation and report sources, figures, the final report and presentation, a small runnable real-data demo, all 36 selected checkpoints, training logs, validation predictions, 1,221 main/ablation held-out prediction pairs, and the three first-frame diagnostic pairs. Clean-preview evidence and the independent output audit are retained as well.

Raw MP4/CSV files, full prepared sensor samples, full feature caches, the virtual environment, and temporary build runtimes are excluded. `results/features_extraction.json` is a byte-for-byte copy of the final extraction receipt; it retains the image-encoder provenance and every cache's size, SHA-256, and measured extraction time without bundling the large arrays. The pinned download and preprocessing commands remain in `README.md`.

## Compact real-data demo

`demo/clean.npz` contains one example per class: the first test row for that class in the frozen clean-cache order. Predictions do not influence this selection. The selected examples are UsbPlug_76, PullDrawer_8, PourWater_9, Stir_14, WipeBoard_33, Hammer_3, Unzip_2, and SqueezeToothpaste_8. `demo/selection.json` records their source rows and hashes. `demo/gated_seed42.pt` is byte-identical to the saved best gated seed-42 checkpoint and preserves its training-only standardizer.

After installing the documented Python dependencies, run:

```bash
python scripts/demo.py
python scripts/demo.py --modalities ts
python scripts/demo.py --id PullDrawer_8 --modalities ts
```

The demo does not download the dataset or image-encoder weights. `demo/verification.json` records actual VTS and TS inference for all eight examples and agreement with the formal held-out predictions. The predetermined PullDrawer_8 example becomes a Hammer prediction when V is missing; it is retained. These eight examples demonstrate inference behavior and are not a separate performance estimate.

## Verify the complete submission

Unzip `dist/freetacman-fusion-submission.zip`, change into its `freetacman-fusion/` directory, and run:

```bash
python scripts/verify_delivery.py --mode files
```

Verification uses only the Python standard library. `delivery_manifest.json` lists the exact size and SHA-256 of each included file and records the frozen experiment-source hashes. The manifest does not include a hash of itself; the submission ZIP and external checksum ledger cover the manifest's bytes.

At the original packaging location, the following command also verifies the complete ZIP, all evidence ZIPs, and `dist/SHA256SUMS`:

```bash
python scripts/verify_delivery.py
```

The external checksum ledger uses paths relative to the repository root. It can also be checked there with `sha256sum -c dist/SHA256SUMS`.

`dist/freetacman-fusion-source.zip` is an additional small source snapshot for GitHub. It includes code, fixed manifests, report sources, and graphics, with its own `source_manifest.json`; it excludes trained weights, prediction evidence, demo arrays, and final PDF/PPT. The automatic verifier also checks this ZIP when present. Use the full submission or the separately distributed demo/evidence files for pretrained inference.

## Reconstruct GitHub evidence

GitHub evidence is distributed as independently readable `evidence_part_*.zip` files, each strictly below 22,000,000 bytes. They preserve the original `results/` paths and the final report's `docs/build/` logs and receipt; temporary report-preview images are excluded. `evidence_manifest.json` identifies every archive and member by size and SHA-256; no large feature cache is inside these ZIPs.

After obtaining all declared parts and the source files, run from the repository root:

```bash
python scripts/verify_delivery.py --mode evidence
python scripts/unpack_evidence.py
python scripts/verify_delivery.py --mode files
```

The reconstruction command verifies the entire shard set before writing, rejects unsafe paths and differing existing files, and reuses byte-identical files. The full submission ZIP already contains the original evidence directories and does not need these separately distributed shards.

## Rebuild delivery files

These commands preserve the frozen experiment source and check the required checkpoint and prediction counts:

```bash
python scripts/package_delivery.py prepare-demo
python scripts/package_delivery.py evidence
python scripts/package_delivery.py finalize --report delivery/FreeTacMan_Multisensor_Report.pdf --slides delivery/FreeTacMan_Multisensor_Presentation.pptx
```

Run `finalize` only after report and presentation generation has finished. It hashes every included file before archiving, rechecks each file while writing, and verifies the completed ZIPs. Changing source, figures, metadata, or reports afterward requires a new finalization so that the manifest and ZIP describe the same version.
