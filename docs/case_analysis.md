# Reproducible descriptive case analysis

The case study supplements the full held-out evaluation. It does not estimate a success rate and does not select a model, checkpoint, threshold, or augmentation. The examples are selected after prediction using fixed rules recorded in [the selection protocol](../results/case_selection_protocol.json). All cases use training seed 42 and the same frozen test split as the quantitative evaluation.

## Inputs and provenance

The script consumes saved probabilities, predictions, modality availability, and gate weights from `results/evaluation/{gated,concat,v}/seed_42/`. It requires the complete formal evaluation receipt and aggregate, including clean evaluation, 50% V occlusion, and both combined faults. It also waits for the evaluation phase to finish successfully and its cached-efficiency measurements to be written, so plotting does not compete with that CPU timing experiment. It checks that every prediction file has the same test IDs and labels as `manifests/splits.json`.

Each selected demonstration is loaded from `data/samples/<demo_id>.npz`. Its metadata must identify the same test label and source signature. The output records prediction-file SHA-256 hashes, the evaluation-manifest hash, the split hash, and the original video frame indices and timestamps for the displayed sample. IDs and timestamps are provenance fields, not model inputs.

The script reads frozen predictions. It does not rerun training or alter a checkpoint after inspecting the test cases.

## Fixed selection rules

The three cases have distinct demonstration IDs. Ranking ties are resolved by lexicographic demonstration ID and then condition name.

**Case A: a recovery relative to vision only.** Among examples that the gated classifier predicts correctly and the V-only classifier predicts incorrectly under 50% V occlusion, select the largest difference between their true-class probabilities. If no such example exists, select the largest V-only clean-to-occluded true-class probability decrease and label it as a sensitivity example. The fallback is not described as a successful recovery.

**Case B: sensitivity of the gated classifier.** Among remaining test IDs, select the largest decrease in the gated classifier's true-class probability between clean input and 50% V occlusion. This selection does not require the prediction to become incorrect. The output reports whether it remained correct.

**Case C: a combined-fault failure.** Among remaining test IDs that the gated classifier misclassifies under either combined condition, select the incorrectly predicted class with the largest reported probability. The conditions are V occlusion of 30% with S missing, and V missing with T Gaussian noise of standard deviation 0.05. If no remaining failure exists, select the lowest true-class probability across these conditions and explicitly label it as a low-confidence example rather than a failure.

These rules intentionally select informative extremes. Consequently, the figure must be called a descriptive post-hoc case study. Its examples must not be used to claim that such recoveries or failures are typical.

## Full-population context

For every inspected condition, `results/cases.json` also preserves the full 96-example test-population accuracy, Macro-F1, valid-example count, and mean true-class probability for each of the three methods. Paired gated/V-only counts distinguish both correct, gated correct only, V-only correct only, and both wrong. When V is absent, V-only has no usable input and remains N/A.

The main results retain their three-seed evaluation and family-balanced robustness summary. The case study's single fixed seed does not replace those results.

## Images, probabilities, and weights

Every preview uses the fixed ninth sample of the 16-position sequence. It uses the same 128×128 encoder input and deterministic pixel-corruption function as feature extraction. The V occlusion mask therefore matches the evaluated example; under T noise, both tactile cameras use their original deterministic noise realization. A gray image explicitly labelled `MISSING` represents unavailable V. It is a visualization of missingness, not a fabricated sensor observation.

The display preserves V = camera3 and T = camera1 + camera2. The tactile streams are labelled T1 and T2 because anatomical left/right identity was not established.

For each selected case, the JSON saves all eight class probabilities for gated, concat, and V-only under clean input and the displayed condition. The figure shows the predicted label and its probability alongside the true-class probability. It separately shows the gated model's mean V/T/S weights and all 16 per-position weight triples. Missing modalities must have exactly zero mass; surviving weights must sum to one.

Gate values describe the model's routing decisions. They are not causal feature importance, calibrated sensor reliability, or proof that a particular quality statistic caused a successful prediction. Comparisons between clean and corrupted weights are descriptive observations.

## Observed cases and limits

The fixed rules selected the following three held-out examples. Probabilities are from the saved seed-42 predictions in [the complete case record](../results/cases.json); values below are rounded to three decimals.

| Case | Demonstration and fault | Gated outcome | Comparison and interpretation |
| --- | --- | --- | --- |
| A | `SqueezeToothpaste_143`, 50% V occlusion | Correct, true-class probability 0.765; mean V weight falls from 0.473 to 0.099 | V-only predicts WipeBoard, with true-class probability 0.051. Concat is also correct with probability 0.628, so this is a recovery relative to V-only, not an exclusive gated success. |
| B | `SqueezeToothpaste_92`, 50% V occlusion | Incorrect Stir prediction with probability 0.403; true-class probability falls from 0.816 to 0.223 | Concat remains correct with probability 0.567. Mean V weight falls from 0.509 to 0.129, showing that downweighting corrupted vision does not guarantee a correct decision. |
| C | `Unzip_111`, V missing and T noise with standard deviation 0.05 | Incorrect Stir prediction with probability 0.587; true-class probability is 0.305 | Concat also predicts Stir, while V-only is N/A. Mean gate mass is V/T/S = 0.000/0.677/0.323. The missing vision stream receives exactly zero weight. |

These are selected extremes, so their interpretation accompanies the complete seed-42 population of 96 test demonstrations:

| Condition | Gated accuracy / Macro-F1 | Concat accuracy / Macro-F1 | V-only accuracy / Macro-F1 |
| --- | --- | --- | --- |
| Clean | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| V occlusion 50% | 0.969 / 0.969 | 0.938 / 0.937 | 0.448 / 0.370 |
| V occlusion 30%, S missing | 0.969 / 0.969 | 0.875 / 0.871 | 0.792 / 0.782 |
| V missing, T noise 0.05 | 0.542 / 0.449 | 0.542 / 0.455 | N/A |

Under 50% V occlusion, paired outcomes are 42 both correct, 51 gated-only correct, one V-only correct, and two both wrong. The combined vision-missing/tactile-noise condition is a substantive failure regime for both learned fusion methods. The main three-seed results and remaining baselines must be consulted before making an overall method comparison; this single-seed illustration cannot establish universal superiority.

## Reproduction

After the formal evaluation finishes, run:

```bash
.venv/bin/python scripts/analyze_cases.py
```

During an active experiment, the same script can wait for complete evaluation receipts:

```bash
.venv/bin/python scripts/analyze_cases.py --wait-for-evaluation
```

The first invocation preserves the fixed protocol. Later invocations reject a changed protocol instead of silently replacing it. Outputs are `results/cases.json`, `artifacts/figures/cases.png`, `artifacts/figures/cases.pdf`, individual `case_A`, `case_B`, and `case_C` PNG/PDF panels, and individual image thumbnails in the same directory. The separate panels support readable report and presentation layout without changing the selected examples. When a panel is reused, its caption must retain the descriptive post-hoc designation and its selection rule.
