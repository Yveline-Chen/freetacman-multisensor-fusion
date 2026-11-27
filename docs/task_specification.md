# Approved coursework specification

Project: Robust visual, tactile and motion-state manipulation recognition with FreeTacMan.

This file records the user's accepted implementation plan supplied on 2026-11-27. It is a specification, not an experimental result.

## Data and inputs

- Official dataset: OpenDriveLab/FreeTacMan, pinned revision, complete demonstrations only.
- Label order: UsbPlug, PullDrawer, PourWater, Stir, WipeBoard, Hammer, Unzip, SqueezeToothpaste.
- Target 80 demonstrations per class, 640 total. Use 60 per class only if a measured resource constraint requires it; disclose any change.
- Per-class split 56 train / 12 validation / 12 test. Split seed 42. Group complete demonstrations and any identified duplicate or shared-session groups. Force previously inspected UsbPlug_100 through UsbPlug_109 into training/development.
- V: one ordinary scene/wrist RGB camera. T: both optical tactile cameras together. Confirm camera identities from actual images.
- Sample 16 ordered positions independently by normalized recording progress for videos and trajectories. Retain original video indices/time and CSV times. Do not claim exact timestamp synchronization.
- S: relative TCP position (3), rotation vector of the quaternion relative to the initial orientation (3), relative gripper distance (1).
- Training-only normalization. IDs, filenames, class folder names and absolute timestamps are metadata only and never model inputs.

## Model and training

- Shared frozen ImageNet ResNet18 image encoder; cache image features.
- Vision features 512, two tactile vectors concatenated to1024, state7. Project each modality to128.
- Gated fusion uses per-time features, observed quality and availability. Missing modality gets exactly zero mass; remaining weights sum to1.
- Quality features are observed image brightness, contrast, clarity, clipping/constant-pixel statistics and state validity/continuity measures. Never provide corruption severity or labels to the model.
- GRU temporal classifier. Main methods: V-only, T-only, S-only, equal probability late fusion, concat fusion, official EmbraceNet fusion module, quality-aware gated fusion.
- Concat, EmbraceNet and gated methods share external augmentation and whole-modality dropout (p=0.3, drop exactly one randomly selected modality). Concat receives the same explicit quality statistics as gated.
- Ablations: fixed equal feature fusion; learned gate without quality; full gate without modality dropout; V+T-only retrained.
- AdamW lr1e-3, batch32, maximum50 epochs, early stop after8 epochs without validation Macro-F1 improvement. Seeds42,43,44 share one frozen split. Select checkpoint by validation Macro-F1 only.
- Evaluate original official EmbraceNet stochastic module with a documented fixed seeded sampling protocol. Preserve upstream code/license/commit and describe adaptation.

## Evaluation

- Main metrics Macro-F1, accuracy, per-class metrics, confusion matrix; report three-seed mean and sample standard deviation.
- Missing: all seven nonempty subsets of V/T/S. Availability shared among methods. Late fusion renormalizes surviving branches. A missing sole input means N/A for a single-modality model.
- Pixel Gaussian noise on [0,1]: sigma0.02,0.05,0.10, separately V and T. Corrupt pixels before encoder and recompute quality/features.
- Pixel block occlusion: area0.10,0.30,0.50, separately V and T; location fixed within each demonstration, both T views affected under the T condition.
- Temporal mismatch: shift T jointly by-2,-1,0,+1,+2 samples. Evaluate all conditions on base indices2..13 (12 steps). Include common V/T/S shifted window and T-only shifted-window controls. Compare to12-step zero-shift, not16-step clean score.
- Combined: V occlusion0.30 + S missing; V missing + T noise0.05.
- Balanced robustness summary: first average within each missing/noise/occlusion family, then equal weight among three families. Report time shifts separately. Preserve individual conditions and worst condition.
- Optional first-frame V diagnosis of static appearance shortcuts.
- Efficiency: model and trainable parameters, per-run training time, memory where observable, complete image-encoding+classification latency, cached classification latency, isolated fusion latency. Same hardware and warmed batch/sequence sizes, explicitly identify CPU or GPU.

## Deliverables

- Full reproducible source, environment, dataset manifest/split, preprocessing/train/eval/plot scripts, official baseline license, configs, seeds, actual logs/checkpoints/predictions/metrics.
- Small real-data demo with probabilities and fusion weights, plus complete reproduction entry.
- Dataset multimodal examples; method diagram; main comparison; confusion matrices; robustness curves; weight responses; ablation/efficiency/cases.
-8–9page IEEE Conference10pt two-column technical report,12slide presentation, combined submission ZIP and GitHub repository. Actual results only, with limitations clearly distinguished from results.
- First author remains the user. Three teammate names and actual contributions are not supplied; do not invent them. Proposed roles are planning metadata, not evidence of actual work.
- Internal delivery target November28evening; November29submission buffer. No external course submission is authorized by repository upload alone.

## Implementation contract

- Project root /workspace/scratch/9f5e0b25079e/freetacman-fusion.
- Per-demo sampled data: data/samples/<sample_id>.npz; frames uint8[T=16,C=3,H=224,W=224,RGB=3] ordered V,T-left,T-right; state float32[16,7], original timestamps/indices retained. Source manifest identifies actual camera identities.
- Cache files data/features/<condition>.npz contain v[N,16,512],t[N,16,1024],s[N,16,7],quality[N,16,3,5],available[N,16,3],labels[N],ids[N],split[N]. Splits are train,val,test strings. Fixed dataset row order across all condition files.
- Conditions: clean,v_noise_002,v_noise_005,v_noise_010,t_noise_002,t_noise_005,t_noise_010,v_occ_010,v_occ_030,v_occ_050,t_occ_010,t_occ_030,t_occ_050. Missingness and temporal offsets are applied at feature level during evaluation. Combined conditions reuse matching corruption cache with availability adjusted.
- Training augmentations use a fixed predeclared subset of pixel-corruption caches equally for applicable methods. Test results never control those choices.
- Runtime root-managed .venv/bin/python. No fake data in reported experiments. Synthetic arrays are permitted solely for clearly labelled unit tests.
