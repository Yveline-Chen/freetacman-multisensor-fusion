# Experimental protocol

**Project:** Robust visual, tactile and motion-state manipulation recognition with FreeTacMan  
**Chinese title:** 面向模态缺失与观测退化的视觉—触觉—运动状态融合操作识别——基于 FreeTacMan 的实验研究  
**Protocol version:** 1.0, 2026-11-27  
**Status:** prespecified experimental design; this document contains no measured results.

This protocol operationalizes the accepted specification in `task_specification.md`. The source manifest, split, preprocessing configuration and experiment configuration are the executable record. Any departure from this document must be recorded with a reason and its timing relative to test-set evaluation. A planned experiment is not a completed experiment until its run configuration, checkpoint, predictions and metrics exist.

## 1. Research questions and scope

1. Does combining scene vision (V), two optical tactile streams (jointly T), and motion state (S) improve eight-class demonstration recognition over the individual modalities?
2. How do missing modalities, image noise, persistent image occlusion and relative temporal offsets change recognition performance?
3. Under matched preprocessing, augmentation and model-selection rules, does a quality-aware gate improve robustness over probability averaging, feature concatenation and the official EmbraceNet fusion module?

The unit of prediction is a complete recorded demonstration. The label is its source manipulation-task category. The task is supervised recognition, not robot policy learning, contact localization, or physical manipulation success prediction. No claim about successful robot execution follows from classification accuracy.

## 2. Dataset, sample selection and split

### 2.1 Source and provenance

Use the official `OpenDriveLab/FreeTacMan` dataset, pin its immutable revision and retain the upstream file paths. The data manifest must record task, demonstration ID, split, source revision, file size and checksum, the three selected camera identities, CSV fields, decoded frame counts, trajectory length and validation status. Downloaded counts and usable counts must be reported separately.

The frozen source revision is `030316fb41d6fa1e58cccb4bbe0f6fddbb932671`. The selected manifest contains 640 demonstrations and 4,940,715,226 source-file bytes before sampling. `manifests/splits.json` fixes the 56/12/12 per-class split; its recorded SHA-256 is `ddf3d50bc2567347ef4aace1ae26b6767dcbd66eb7a199d5ff2eeabcb8e87e3d`. Selection is complete; downstream decode/audit receipts determine the final validated count.

The FreeTacMan paper and public dataset card describe a larger corpus; these aggregate figures are contextual and must not be presented as the number of examples used in this project. Authoritative source links are collected in `third_party_sources.md`.

### 2.2 Label order and target size

| Label | Source task | Chinese description | Train | Validation | Test |
|---:|---|---|---:|---:|---:|
| 0 | UsbPlug | USB 插接 | 56 | 12 | 12 |
| 1 | PullDrawer | 拉抽屉 | 56 | 12 | 12 |
| 2 | PourWater | 倒水 | 56 | 12 | 12 |
| 3 | Stir | 搅拌 | 56 | 12 | 12 |
| 4 | WipeBoard | 擦板 | 56 | 12 | 12 |
| 5 | Hammer | 锤击 | 56 | 12 | 12 |
| 6 | Unzip | 拉开拉链 | 56 | 12 | 12 |
| 7 | SqueezeToothpaste | 挤牙膏 | 56 | 12 | 12 |
| **Total** | **8 classes** | | **448** | **96** | **96** |

Target: 80 complete demonstrations per class, 640 total. A reduction to 60 per class is permitted only for a measured resource or availability constraint, before inspecting comparative test results. In that case the manifest and report must give the resulting counts and split, while preserving the main methods, ablations and three training seeds. Do not silently substitute a synthetic or incomplete demonstration.

### 2.3 Integrity and leakage prevention

- Validate the presence and decodability of the scene video, both tactile videos and required trajectory fields before freezing the subset.
- Confirm camera roles from actual multi-view example frames; never infer that a numbered camera is tactile solely from its filename.
- Split whole demonstrations with split seed **42**. All frames, windows, sensor streams and augmented versions of one demonstration remain in the same partition.
- Put the previously inspected `UsbPlug_100` through `UsbPlug_109` in training/development. They cannot enter final validation or test evaluation.
- Where provenance identifies a common recording session, original long trajectory or duplicate group, assign that group to a single partition. Detect exact duplicate files with checksums and record any additional duplicate screening performed.
- If reliable session metadata is absent, explicitly state that a demonstration-level split does not establish generalization to unseen sessions, objects, backgrounds or environments.
- Freeze and hash the manifest and split before model comparison. Do not move difficult examples between partitions after observing scores.
- Class names, filenames, IDs, directory paths and absolute timestamps are metadata, never features.

## 3. Input construction

### 3.1 Sampling and temporal meaning

For each demonstration, sample **16 ordered positions** along normalized recording progress independently for every video and its trajectory. Retain the original frame indices, video times, trajectory indices and available CSV timestamps in the sampled record.

The common index denotes relative progress through a recording. This is **not verified hardware timestamp synchronization**. Relative-offset experiments therefore test sensitivity to perturbing progress alignment, not a measured tolerance in milliseconds. Any conversion from a sample offset to time would depend on that demonstration's recording duration and must be explicitly derived.

### 3.2 Modalities

- **V:** `camera3`, the visually verified scene/wrist RGB stream.
- **T:** `camera1` and `camera2`, two verified optical tactile streams, treated together as one modality. The anatomical left/right identities have not been established, so call them tactile sensor 1 and tactile sensor 2. Encode each image separately and concatenate its 512-dimensional image features to obtain a 1,024-dimensional tactile vector.
- **S:** seven relative motion-state values: TCP position relative to the initial position (3), relative orientation as a rotation vector (3), and gripper distance relative to its initial value (1).

Quaternion ordering and the multiplication convention for relative rotation must be explicit in preprocessing code. Normalize quaternions, handle sign equivalence, and check finite values before conversion. Missing or invalid state values must not be silently interpreted as valid zero motion. Fit all state scaling and any learned quality normalization on the training set only; save the fitted statistics.

### 3.3 Image representation and quality

Use one frozen ImageNet-pretrained ResNet18 image encoder shared by the scene and both tactile streams. Record the exact TorchVision weights identifier, downloaded weights checksum, image resizing/cropping and normalization. Cache per-frame features so every method sees the same image representation.

Sampled RGB frames are retained at 224 × 224; the encoder receives a uniformly selected **128 × 128** resize for every method and condition. This choice was made before model comparison from a six-thread CPU throughput pilot: 60.97, 130.77 and 237.61 images/s at 224, 160 and 128 pixels respectively (batch 32, one warm-up batch and three timed batches). The receipt is `results/runtime.json`. The pilot is an implementation resource measurement, not a claim about recognition accuracy. Corruptions are generated at the actual documented encoder-input resolution and all methods share the resulting cache.

Provide the gate with **observed** quality statistics and availability indicators. Appropriate image quantities include luminance, contrast, sharpness and saturation/constant-region statistics; state quantities include validity and continuity statistics. The actual five-channel quality schema per modality, formulas, scaling and treatment of invalid values must be stored in the preprocessing configuration or feature metadata. Do not name channels in the report that the implementation does not compute.

Corruption type, injected noise standard deviation, intended occlusion area, test-condition identifier, task label, and whether the example is train or test must never be supplied as gate inputs. A quality estimate computed from corrupted pixels is permitted; an oracle severity label is not.

### 3.4 Cache contract

Each condition uses a consistent row order and these arrays:

| Array | Shape | Meaning |
|---|---|---|
| `v` | N × 16 × 512 | scene image features |
| `t` | N × 16 × 1024 | concatenated tactile image features |
| `s` | N × 16 × 7 | relative motion state |
| `quality` | N × 16 × 3 × 5 | observed per-modality quality |
| `available` | N × 16 × 3 | sensor availability |
| `labels` | N | integer class IDs |
| `ids` | N | demonstration IDs, metadata only |
| `split` | N | `train`, `val`, or `test`, metadata only |

Pixel corruptions must be applied **before** recomputing image quality and frozen encoder features. Feature-space Gaussian perturbation is not an image-noise experiment and must not be substituted under that name. Missingness and temporal offsets can be applied to existing feature sequences with the same operations applied to the associated quality and availability arrays.

## 4. Models and fair comparisons

### 4.1 Common components

Map V, T and S to a common 128-dimensional representation with modality-specific learned projections. Feed the fused sequence into a small GRU and an eight-class classifier. The selected GRU hidden size and all dropout settings must be recorded once in the configuration and applied consistently to the corresponding comparisons. If CPU resource measurements justify a smaller hidden size, document the change before examining comparative test results.

Let the projected features be z(V,t), z(T,t) and z(S,t). The proposed model computes learned scores from permitted features, observed quality and availability, masks unavailable modalities, and normalizes over the remaining modalities:

`h[t] = alpha[V,t] * z[V,t] + alpha[T,t] * z[T,t] + alpha[S,t] * z[S,t]`.

For every valid time point, unavailable modalities have exactly zero weight and the remaining weights sum to one. An all-missing example is invalid and must be rejected or explicitly marked unsupported, not assigned a fabricated probability vector.

### 4.2 Main comparison

| Method | Input / fusion | Required interpretation |
|---|---|---|
| V-only | scene sequence | single-sensor visual baseline |
| T-only | both tactile sequences jointly | single tactile-modality baseline |
| S-only | seven relative state channels | motion-state baseline |
| Late Fusion | equal mean of available unimodal probabilities | no separately trained fusion head |
| Concat Fusion | projected features plus the same explicit quality inputs | simple learned feature fusion control |
| EmbraceNet | official stochastic fusion module adapted to per-time features | official module reproduction on a new task |
| Quality-aware gate | per-time masked learned weights, followed by GRU | proposed method |

All methods use the same frozen split, base representations, state preprocessing, training budget, validation metric, corruption realizations and training-seed set. Concat, EmbraceNet and the proposed method receive the same external augmentation and modality-dropout schedule. The concatenation comparison receives the same explicit quality information as the full gate; otherwise gains could be attributed to an additional input rather than the fusion mechanism.

For EmbraceNet, retain the upstream source, license, immutable commit and local adaptation description. State accurately that the **official fusion module** is reproduced within this common recognition pipeline. This does not reproduce the original paper's datasets or headline results. Because the official module samples features, document a fixed evaluation seed and whether a single sample or a fixed number of Monte Carlo passes is used. Keep that procedure identical across conditions and include its cost in inference timing.

### 4.3 Training and checkpoint selection

| Setting | Prespecified value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Early stopping | 8 consecutive epochs without validation Macro-F1 improvement |
| Training seeds | 42, 43, 44 |
| Split | the same fixed split for all seeds |
| Selected checkpoint | highest validation Macro-F1; deterministic tie rule |
| Whole-modality dropout | probability 0.3 of dropping exactly one uniformly selected available modality |

The learning rate, weight decay, GRU size, corruption-augmentation subset, sampling probabilities and tie-breaking rule must be recorded in run configuration. Declare the training augmentation subset before test evaluation. A run can use only augmentation data from its training partition. Validation is used for checkpoint selection; test metrics cannot control hyperparameters, augmentation severity, sample selection or stopping.

### 4.4 Ablations and diagnostic

Train each ablation from scratch under the same seed and selection protocol:

1. Replace learned gate weights with equal feature weights over available modalities.
2. Remove explicit quality inputs while retaining a learned feature-conditioned gate.
3. Remove training-time whole-modality dropout from the full gate.
4. Remove S and retrain a V+T gate; this is not merely the full model tested with S missing.

A first-frame-only visual diagnostic may be added to quantify how much normal-condition recognition depends on static appearance. Clearly label its training/evaluation setup and do not conflate it with the V-only 16-frame baseline. If visuals already identify task-specific objects/backgrounds, discuss that shortcut rather than interpreting high classification accuracy as proof of rich contact reasoning.

## 5. Evaluation conditions

Use one fixed held-out test set for every reported condition. Corruptions are deterministic by demonstration ID, condition and a declared corruption seed, independent of the model's training seed. All methods receive identical corrupted observations. Do not choose corruption locations in response to predictions.

### 5.1 Clean and missing modalities

Evaluate all seven nonempty input combinations: VTS, VT, VS, TS, V, T and S. Communicate the same availability mask to every applicable method. Zero unavailable standardized features and quality consistently, then use the method's documented missing-input mechanism. Late Fusion averages only surviving probability branches. When a single-modality model's sole sensor is unavailable, report **N/A**, not zero accuracy and not an invented prediction.

VTS is the normal 16-step condition. The other six combinations form the missing-modality family used in the robustness summary. A retrained V+T model and a VTS model evaluated under missing S must remain separately named.

### 5.2 Image Gaussian noise

Add independent zero-mean Gaussian noise to image intensities scaled to [0,1], clip back to [0,1], and then apply the documented encoder transform. Standard deviations: 0.02, 0.05 and 0.10, with clean sigma 0 as the reference. Test V corruption and T corruption separately. T corruption affects both tactile streams.

Record whether noise is sampled independently across pixels, channels, frames and the two tactile cameras. Recompute quality and ResNet features after corruption. The main noise family has six nonzero conditions: two modalities times three severities.

### 5.3 Persistent image occlusion

Use one opaque rectangular block occupying approximately 10%, 30% or 50% of the image area, with a fixed location throughout each demonstration. Define the block aspect ratio, rounding, random-position rule and fill color in configuration. Report the realized area if pixel rounding matters. Test V and T separately; both tactile views are affected in a T condition. A deterministic view-specific rectangle is acceptable if its location remains fixed across time and the view policy is documented.

Occlude pixels before computing image quality and encoder features. The occlusion family has six conditions: two modalities times three area levels.

### 5.4 Relative temporal offset and window controls

For each offset delta in {-2,-1,0,+1,+2}, use V and S at base positions 2 through 13 inclusive (12 steps), and both tactile streams at positions `2+delta` through `13+delta`. Shift the associated tactile quality/availability in the same way. The index range stays inside the original 16 steps, so no wrap-around, repeated-edge padding or artificial zeros are needed.

Include two controls:

- **Common-window shift:** move V, T and S together to positions `2+delta` through `13+delta`.
- **T-only shifted window:** evaluate the tactile-only model on exactly the tactile window used by the relative-shift experiment.

Compare every offset with the **12-step delta=0** condition. A 16-step clean reference is not a valid isolated baseline for this experiment. Common-window and T-only controls help distinguish altered event content from altered cross-modal alignment. The horizontal axis is sample offset, not milliseconds.

### 5.5 Combined degradation

Evaluate two prespecified combinations using the same cached image corruptions and availability operations:

- V occlusion 30% together with S missing.
- V missing together with T Gaussian noise sigma 0.05.

Report these conditions individually. Do not retroactively select the most favorable combinations for the proposed method.

## 6. Metrics and aggregation

Use Macro-F1 over the fixed eight-label set as the primary metric, with per-class zero-division behavior fixed at zero. Also report accuracy, per-class precision/recall/F1, class counts and confusion matrices. Preserve per-demonstration predictions and probabilities for each seed and condition.

Report the mean and **sample standard deviation (ddof=1)** over training seeds 42, 43 and 44. These are three training repetitions on one shared test split; they are not three independent datasets and the standard deviation is not a confidence interval. If uncertainty intervals are added, identify the resampling unit and method and keep dependence across paired predictions intact.

For fusion methods, let R_missing be the arithmetic mean of Macro-F1 over the six nonfull input combinations; R_noise the mean over the six nonzero image-noise conditions; and R_occ the mean over the six occlusion conditions. Define balanced robustness as:

`R = (R_missing + R_noise + R_occ) / 3`.

Compute each summary within a training seed, then average the seed-level summaries. Do not include the clean condition in degradation-family means. Keep timing-offset and combined-degradation results separate from R. Report the individual family means, individual conditions, worst condition and drop relative to the applicable clean reference so the aggregate cannot conceal a failure mode. Do not average N/A unimodal cells into a fusion robustness ranking.

Select illustrative examples by a reproducible rule, such as largest loss under a stated corruption or a prespecified class list. Show successes and representative failures. Per-example gate weights are descriptive model responses, not calibrated sensor reliability or causal evidence of modality importance.

## 7. Efficiency protocol

Record CPU model, core/thread configuration, memory, operating system, Python/PyTorch/TorchVision versions and any GPU actually used. The current execution environment is CPU-only; GPU latency or peak GPU memory must be reported as unavailable if no GPU is used, never as measured zero.

Measure the following under the same batch size (including batch-one per-demonstration timing), 16-step length, image resolution, warm-up count and repeat count:

1. Total parameters, and trainable parameters. Count a shared frozen ResNet18 once in unique stored parameters; its computation is still required for three image streams.
2. Training wall time per seed, trained epochs and checkpoint-selection outcome. Include separate one-time image extraction/cache costs.
3. Peak memory where directly observable, with the measurement method. Distinguish process RSS from GPU allocated memory.
4. Complete inference: image preprocessing/encoding plus state processing, fusion and classification for one sampled demonstration. State clearly whether video file decoding is inside or outside this timed region.
5. Cached-feature classifier latency, excluding the encoder.
6. Isolated fusion-module latency, using fixed prepared tensors; include EmbraceNet Monte Carlo repetitions if present.

Use warm-up and repeated measurements, report median and preferably p95, and state CPU thread count. Synchronize GPU operations only if a GPU is actually used. Avoid comparing cold disk reads with warmed cached tensors under one latency label. Training on cached frozen features reduces repeated training cost; it does not remove the encoder from a deployed full inference pipeline.

## 8. Evidence and reporting rules

- All final tables and figures must be generated from saved machine-readable results, never manually invented or adjusted.
- Preserve configuration, source revision, training log, selected checkpoint, prediction file, metrics and timing receipt for every reported run.
- Record failed or incomplete runs; do not replace them with planned values or hide them inside an average.
- Separate implementation verification from empirical evidence. Synthetic arrays may test tensor shapes or masking, but cannot enter any reported coursework performance number or demo described as real data.
- Limit conclusions to this subset, split, representation and degradation family. Discuss background/object shortcuts, unknown session separation, progress alignment, small test size, frozen generic image features and CPU resource limitations where relevant.
- The quality-aware gate is a tested hypothesis. If simple fusion or one modality performs better, report it directly and explain the observed scope of the result.

## 9. Deliverables and final acceptance

The repository must contain the pinned data manifest and fixed split; source and environment; data download/sampling/feature extraction/training/evaluation/plotting commands; every method's configuration; three-seed logs and checkpoints; predictions and summary metrics; upstream source/license notices; and a small real-data demo producing class probabilities and fusion weights.

Deliver an 8–9-page IEEE Conference 10-point two-column report, exactly 12 Chinese presentation slides, and a submission ZIP containing the report, PPTX, reproducibility materials and repository link. Source files must accompany rendered artifacts. Report and slides must use the same results as the repository. `report_outline.md` maps their narrative to the experiment evidence.

The user is first author. **陈亿林** is a proposed name from prior project context, not independently confirmed in the current task; this status is explicit in `configs/submission_metadata.json`. Names, affiliations, student IDs and actual contributions for the other three planned members remain editable metadata until supplied. Proposed division of work is not evidence that a person completed that work. Do not invent names or contribution claims. Repository creation/upload is authorized; external course submission is a separate action and is not implied by that authorization.

The internal target is 2026-11-28 evening with 2026-11-29 as checking/submission buffer. A deadline does not authorize replacing missing experimental evidence with plausible numbers.
