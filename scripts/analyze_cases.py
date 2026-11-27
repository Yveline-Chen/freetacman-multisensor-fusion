#!/usr/bin/env python3
"""Reproducible descriptive case selection from completed held-out predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


METHODS = ("gated", "concat", "v")
CONDITIONS = ("clean", "v_occ_050", "combined_v_occ030_s_missing", "combined_v_missing_t_noise005")
LABELS = ("UsbPlug", "PullDrawer", "PourWater", "Stir", "WipeBoard", "Hammer", "Unzip", "SqueezeToothpaste")
SHORT_LABELS = ("USB", "Drawer", "Pour", "Stir", "Wipe", "Hammer", "Unzip", "Paste")
CONDITION_PIXELS = {"clean": "clean", "v_occ_050": "v_occ_050", "combined_v_occ030_s_missing": "v_occ_030", "combined_v_missing_t_noise005": "t_noise_005"}
CONDITION_MODALITIES = {"clean": (0, 1, 2), "v_occ_050": (0, 1, 2), "combined_v_occ030_s_missing": (0, 1), "combined_v_missing_t_noise005": (1, 2)}
DISPLAY_CONDITIONS = {"v_occ_050": "50% V occlusion", "combined_v_occ030_s_missing": "30% V occlusion + S missing", "combined_v_missing_t_noise005": "V missing + T noise (sigma=0.05)"}
COLORS = ("#0072B2", "#D55E00", "#009E73")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def declare_protocol(path, manifest_path, orchestration_path, evaluation_root):
    protocol = {"seed": 42, "methods": list(METHODS), "conditions": list(CONDITIONS), "preview_sample_index_zero_based": 8, "selection_rules": ["A: Among gated-correct and V-only-wrong test examples under V occlusion0.50, select the largest gated-minus-V true-class probability margin; if none exist, select the largest V-only clean-to-occluded true-class probability decrease.", "B: Among remaining test IDs, select the largest gated clean-to-V-occlusion0.50 true-class probability decrease, whether or not the predicted class changes.", "C: Among remaining test IDs misclassified by the gated model under either combined condition, select the most confident incorrect prediction. If no such failure exists, select the combined example with the lowest true-class probability and label it as a low-confidence case, not a failure."], "tie_breaker": "Lexicographic demo ID, then condition name", "distinct_ids": True, "interpretation": "Descriptive post-hoc test-case illustrations chosen by fixed rules. Selected examples do not estimate success rates or causal importance; report full-population comparisons alongside them. No model, threshold, augmentation or checkpoint is changed after inspection.", "all_probabilities": "Save all eight class probabilities for gated, concat and V-only under clean and the displayed corruption. Invalid V-only predictions when V is absent remain N/A.", "weight_interpretation": "Gate weights are model routing weights, not causal feature importance or calibrated sensor reliability.", "split_sha256": sha256(manifest_path)}
    if path.exists():
        existing = read_json(path)
        for key, value in protocol.items():
            if existing.get(key) != value:
                raise ValueError(f"Frozen case-selection protocol differs: {key}")
        return existing
    protocol["declared_at_utc"] = datetime.now(timezone.utc).isoformat()
    protocol["formal_aggregate_existed_at_declaration"] = (evaluation_root / "aggregate.json").is_file()
    if orchestration_path.exists():
        protocol["orchestration_at_declaration"] = read_json(orchestration_path)
    write_json(path, protocol)
    return protocol


def evaluation_ready(root, orchestration_path):
    try:
        orchestration = read_json(orchestration_path)
        phases = orchestration.get("completed_phases", [])
        finished = orchestration.get("stage") == "complete" or any(phase.get("name") == "full_held_out_evaluation" and phase.get("returncode") == 0 for phase in phases)
        if not finished or not read_json(root / "cached_efficiency.json").get("measurements"):
            return False
        aggregate = read_json(root / "aggregate.json")
        receipt = read_json(root / "evaluation_manifest.json")
        if aggregate.get("complete_planned_condition_set") is not True:
            return False
        if not set(METHODS).issubset(receipt["methods"]) or 42 not in receipt["seeds"]:
            return False
        names = {item["name"] for item in receipt["conditions"]}
        return set(CONDITIONS).issubset(names) and all((root / method / "seed_42" / f"{condition}.{extension}").is_file() for method in METHODS for condition in CONDITIONS for extension in ("json", "npz"))
    except (OSError, ValueError, KeyError):
        return False


def load_predictions(evaluation_root, manifest_path):
    sources = {}
    hashes = {}
    expected_rows = [item for item in read_json(manifest_path)["demos"] if item["split"] == "test"]
    expected_ids = [item["demo_id"] for item in expected_rows]
    expected_labels = np.asarray([item["label"] for item in expected_rows])
    first_ids = None
    first_labels = None
    for method in METHODS:
        for condition in CONDITIONS:
            path = evaluation_root / method / "seed_42" / f"{condition}.npz"
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in ("ids", "labels", "probabilities", "valid", "weights", "available", "weight_kind")}
            ids = data["ids"].astype(str)
            if ids.tolist() != expected_ids:
                raise ValueError(f"Evaluation rows differ from the frozen test-only IDs: {path}")
            if not np.array_equal(data["labels"], expected_labels):
                raise ValueError(f"Evaluation labels differ from the frozen test labels: {path}")
            if first_ids is None:
                first_ids, first_labels = ids, data["labels"]
            if not np.array_equal(first_ids, ids) or not np.array_equal(first_labels, data["labels"]):
                raise ValueError(f"Prediction row/label mismatch: {path}")
            data["predicted"] = np.where(data["valid"], np.nan_to_num(data["probabilities"], nan=-1).argmax(axis=-1), -1)
            data["true_probability"] = data["probabilities"][np.arange(len(ids)), data["labels"]]
            if method == "gated":
                valid = data["valid"]
                np.testing.assert_allclose(data["weights"][valid].sum(axis=-1), 1, atol=1e-6)
                if np.any(data["weights"][valid][~data["available"][valid].astype(bool)] != 0):
                    raise ValueError(f"A missing modality received nonzero gate mass: {condition}")
            sources[(method, condition)] = data
            hashes[f"{method}/seed_42/{condition}.npz"] = sha256(path)
    return sources, hashes


def choose_cases(sources):
    clean = sources[("gated", "clean")]
    gated_occ = sources[("gated", "v_occ_050")]
    vision_occ = sources[("v", "v_occ_050")]
    ids = clean["ids"].astype(str)
    labels = clean["labels"]
    used = set()
    selections = []
    recovered = [index for index in range(len(ids)) if gated_occ["valid"][index] and vision_occ["valid"][index] and gated_occ["predicted"][index] == labels[index] and vision_occ["predicted"][index] != labels[index]]
    if recovered:
        index = sorted(recovered, key=lambda i: (-(gated_occ["true_probability"][i] - vision_occ["true_probability"][i]), ids[i]))[0]
        kind = "gated_correct_vision_only_wrong"
        description = "Largest true-class probability advantage among gated-correct / V-only-wrong examples"
    else:
        vision_clean = sources[("v", "clean")]
        index = sorted(range(len(ids)), key=lambda i: (-(vision_clean["true_probability"][i] - vision_occ["true_probability"][i]), ids[i]))[0]
        kind = "vision_sensitivity_fallback"
        description = "No gated-only recovery exists; largest V-only true-class probability decrease"
    selections.append({"case": "A", "index": index, "kind": kind, "condition": "v_occ_050", "selection": description})
    used.add(index)
    index = sorted((i for i in range(len(ids)) if i not in used), key=lambda i: (-(clean["true_probability"][i] - gated_occ["true_probability"][i]), ids[i]))[0]
    selections.append({"case": "B", "index": index, "kind": "largest_gated_probability_decrease", "condition": "v_occ_050", "selection": "Largest gated clean-to-occluded true-class probability decrease among remaining IDs"})
    used.add(index)
    candidates = [(index, condition) for condition in CONDITIONS[2:] for index in range(len(ids)) if index not in used and sources[("gated", condition)]["valid"][index]]
    failures = [(index, condition) for index, condition in candidates if sources[("gated", condition)]["predicted"][index] != labels[index]]
    if failures:
        index, condition = sorted(failures, key=lambda pair: (-np.max(sources[("gated", pair[1])]["probabilities"][pair[0]]), ids[pair[0]], pair[1]))[0]
        kind = "combined_high_confidence_failure"
        description = "Most confident gated misclassification under a combined condition among remaining IDs"
    else:
        index, condition = sorted(candidates, key=lambda pair: (sources[("gated", pair[1])]["true_probability"][pair[0]], ids[pair[0]], pair[1]))[0]
        kind = "combined_low_confidence_fallback"
        description = "No remaining combined-condition failure exists; lowest true-class probability"
    selections.append({"case": "C", "index": index, "kind": kind, "condition": condition, "selection": description})
    return selections


def prediction_record(source, index):
    if not source["valid"][index]:
        return {"valid": False, "predicted_class": None, "predicted_probability": None, "true_class_probability": None, "probabilities": None, "mean_weights": None, "sequence_weights": None, "weight_kind": str(source["weight_kind"]), "reason": "No surviving input for this method"}
    probabilities = source["probabilities"][index]
    prediction = int(source["predicted"][index])
    weights = source["weights"][index]
    have_weights = bool(np.isfinite(weights).all())
    return {"valid": True, "predicted_class": LABELS[prediction], "predicted_label": prediction, "predicted_probability": float(probabilities[prediction]), "true_class_probability": float(source["true_probability"][index]), "correct": prediction == int(source["labels"][index]), "probabilities": probabilities.tolist(), "mean_weights": weights.mean(axis=0).tolist() if have_weights else None, "sequence_weights": weights.tolist() if have_weights else None, "weight_kind": str(source["weight_kind"]), "available": source["available"][index].astype(bool).tolist()}


def population_summary(sources, evaluation_root):
    summary = {}
    for condition in CONDITIONS:
        row = {"n_test": len(sources[("gated", condition)]["ids"]), "methods": {}}
        for method in METHODS:
            data = sources[(method, condition)]
            metrics = read_json(evaluation_root / method / "seed_42" / f"{condition}.json")
            row["methods"][method] = {key: metrics[key] for key in ("n_total", "n_valid", "accuracy", "macro_f1", "status")}
            row["methods"][method]["mean_true_class_probability"] = float(np.mean(data["true_probability"][data["valid"]])) if data["valid"].any() else None
        gated, vision = sources[("gated", condition)], sources[("v", condition)]
        valid = gated["valid"] & vision["valid"]
        correct_gated = gated["predicted"] == gated["labels"]
        correct_vision = vision["predicted"] == vision["labels"]
        row["paired_gated_vs_vision"] = {"n_both_valid": int(valid.sum()), "both_correct": int(np.sum(valid & correct_gated & correct_vision)), "gated_correct_vision_wrong": int(np.sum(valid & correct_gated & ~correct_vision)), "gated_wrong_vision_correct": int(np.sum(valid & ~correct_gated & correct_vision)), "both_wrong": int(np.sum(valid & ~correct_gated & ~correct_vision))}
        summary[condition] = row
    return summary


def build_records(selections, sources, samples_root, manifest_path):
    manifest = read_json(manifest_path)
    frozen_rows = {item["demo_id"]: item for item in manifest["demos"]}
    records = []
    for selection in selections:
        index = selection["index"]
        source = sources[("gated", "clean")]
        demo_id = str(source["ids"][index])
        with np.load(samples_root / f"{demo_id}.npz", allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"]))
            expected = frozen_rows[demo_id]
            if metadata["split"] != expected["split"] or metadata["split"] != "test" or metadata["label"] != expected["label"] or metadata["label"] != int(source["labels"][index]):
                raise ValueError(f"Case source does not match the frozen test labels: {demo_id}")
            if metadata["demo_id"] != demo_id or metadata["source_signature"] != expected["source_signature"] or metadata["sources"] != expected["files"] or metadata["revision"] != manifest["revision"]:
                raise ValueError(f"Case source provenance differs from the frozen source manifest: {demo_id}")
            preview = {"normalized_progress": float(archive["normalized_progress"][8]), "video_frame_indices": archive["video_frame_indices"][8].tolist(), "video_timestamps_seconds": archive["video_timestamps"][8].tolist(), "csv_row_index": int(archive["csv_row_indices"][8]), "csv_timestamp": float(archive["csv_timestamps"][8]), "camera_order": metadata["camera_order"], "source_signature": metadata["source_signature"]}
        model_records = {method: {condition: prediction_record(sources[(method, condition)], index) for condition in ("clean", selection["condition"])} for method in METHODS}
        records.append({**selection, "demo_id": demo_id, "true_label": int(source["labels"][index]), "true_class": LABELS[int(source["labels"][index])], "split": "test", "preview": preview, "predictions": model_records})
    return records


def render_cases(records, samples_root, output_root, image_size):
    from freetacman_fusion.features import corrupt_frames, resize_frames
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox
    from PIL import Image

    output_root.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(13.2, 11.3), facecolor="white")
    outer = figure.add_gridspec(3, 3, width_ratios=(4.7, 4.6, 4.7), left=0.045, right=0.985, top=0.89, bottom=0.075, hspace=0.50, wspace=0.22)
    heading = figure.suptitle("Three descriptive held-out cases | fixed selection rules | seed42", x=0.045, ha="left", y=0.983, fontsize=18, fontweight="bold")
    subtitle = figure.text(0.045, 0.948, "Post-hoc illustrations; full-population comparisons accompany the cases. No training or selection uses these examples.", fontsize=10.5, color="#4B5563")
    for row, record in enumerate(records):
        condition = record["condition"]
        with np.load(samples_root / f"{record['demo_id']}.npz", allow_pickle=False) as archive:
            frames = resize_frames(archive["frames"], image_size)
        clean = corrupt_frames(frames, "clean", record["demo_id"])
        perturbed = corrupt_frames(frames, CONDITION_PIXELS[condition], record["demo_id"])
        images = outer[row, 0].subgridspec(2, 3, hspace=0.13, wspace=0.03)
        label = f"{record['case']}. Post-hoc illustration | {record['demo_id']} | true: {record['true_class']} | {DISPLAY_CONDITIONS[condition]}"
        top = outer[row, :].get_position(figure).y1
        figure.text(0.045, top + 0.026, label, fontsize=12.5, fontweight="bold")
        for variant, block in enumerate((clean, perturbed)):
            for camera in range(3):
                axis = figure.add_subplot(images[variant, camera])
                missing = variant == 1 and camera == 0 and 0 not in CONDITION_MODALITIES[condition]
                image = np.full_like(block[8, camera], 0.85) if missing else block[8, camera]
                axis.imshow(image)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if variant == 0:
                    axis.set_title(("V", "T1", "T2")[camera], fontsize=12, pad=2)
                if camera == 0:
                    axis.set_ylabel("clean" if variant == 0 else "shown fault", fontsize=11)
                if missing:
                    axis.text(0.5, 0.5, "MISSING", transform=axis.transAxes, ha="center", va="center", fontsize=12, fontweight="bold", color="#555555")
                Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255)).save(output_root / f"case_{record['case']}_{'clean' if variant == 0 else 'fault'}_{('v','t1','t2')[camera]}.png")
        axis = figure.add_subplot(outer[row, 1])
        axis.axis("off")
        cells = []
        for method in ("v", "concat", "gated"):
            values = []
            for name in ("clean", condition):
                prediction = record["predictions"][method][name]
                if prediction["valid"]:
                    values.append(f"{SHORT_LABELS[prediction['predicted_label']]} ({prediction['predicted_probability']:.3f})\np(true)={prediction['true_class_probability']:.3f}")
                else:
                    values.append("N/A\nV is absent")
            cells.append([{"v": "V-only", "concat": "Concat", "gated": "Gate"}[method], *values])
        table = axis.table(cellText=cells, colLabels=["method", "clean", "shown fault"], colWidths=[0.19, 0.40, 0.41], loc="upper center", cellLoc="center", bbox=[0, 0.31, 1, 0.69])
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#D4DAE1")
            if r == 0:
                cell.set_facecolor("#E8EEF5")
                cell.get_text().set_fontweight("bold")
        clean_weights = record["predictions"]["gated"]["clean"]["mean_weights"]
        fault_weights = record["predictions"]["gated"][condition]["mean_weights"]
        axis.text(0, 0.22, "Mean gate (V / T / S)", fontsize=12, fontweight="bold")
        axis.text(0, 0.12, "clean: " + " / ".join(f"{value:.3f}" for value in clean_weights), fontsize=12)
        axis.text(0, 0.02, "fault:   " + " / ".join(f"{value:.3f}" for value in fault_weights), fontsize=12)
        axis = figure.add_subplot(outer[row, 2])
        for index, (name, color) in enumerate(zip(("V", "T", "S"), COLORS)):
            clean_weights = np.asarray(record["predictions"]["gated"]["clean"]["sequence_weights"])
            fault_weights = np.asarray(record["predictions"]["gated"][condition]["sequence_weights"])
            positions = np.arange(1, len(fault_weights) + 1)
            axis.plot(positions, clean_weights[:, index], color=color, linestyle="--", alpha=0.45, linewidth=1.1)
            axis.plot(positions, fault_weights[:, index], color=color, label=name, linewidth=1.7)
        axis.set_xlim(1, 16)
        axis.set_ylim(-0.025, 1.025)
        axis.set_xticks([1, 4, 8, 12, 16])
        axis.set_xlabel("normalized-progress sample")
        axis.set_ylabel("gate mass")
        axis.grid(alpha=0.16)
        axis.legend(loc="upper right", ncol=3, frameon=False, fontsize=11)
        axis.set_title("solid: shown fault | dashed: clean", fontsize=11)
    footer = figure.text(0.045, 0.029, "Fixed ninth of 16 samples; 128px inputs and the same synthetic corruption as evaluation. Gray MISSING denotes absent V.\nRouting weights are not causal importance. Class abbreviations are used only in the prediction tables.", fontsize=9.5, color="#4B5563")
    figure.savefig(output_root / "cases.png", dpi=220, facecolor="white")
    figure.savefig(output_root / "cases.pdf", facecolor="white")
    for artist in (heading, subtitle, footer):
        artist.set_visible(False)
    width, height = figure.get_size_inches()
    for row, record in enumerate(records):
        position = outer[row, :].get_position(figure)
        bounds = Bbox.from_extents(0.015 * width, (position.y0 - 0.045) * height, 0.995 * width, (position.y1 + 0.048) * height)
        figure.savefig(output_root / f"case_{record['case']}.png", dpi=220, facecolor="white", bbox_inches=bounds)
        figure.savefig(output_root / f"case_{record['case']}.pdf", facecolor="white", bbox_inches=bounds)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/splits.json")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/samples")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cases.json")
    parser.add_argument("--figures", type=Path, default=ROOT / "artifacts/figures")
    parser.add_argument("--protocol", type=Path, default=ROOT / "results/case_selection_protocol.json")
    parser.add_argument("--orchestration", type=Path, default=ROOT / "results/formal_orchestration.json")
    parser.add_argument("--declare-only", action="store_true")
    parser.add_argument("--wait-for-evaluation", action="store_true")
    parser.add_argument("--timeout", type=int, default=14400)
    args = parser.parse_args()
    protocol = declare_protocol(args.protocol, args.manifest, args.orchestration, args.evaluation)
    if args.declare_only:
        print(f"Recorded fixed case-selection rules at {args.protocol}", flush=True)
        return
    deadline = time.monotonic() + args.timeout
    while not evaluation_ready(args.evaluation, args.orchestration):
        if not args.wait_for_evaluation:
            raise SystemExit("Full formal evaluation receipts are not ready. Use --wait-for-evaluation to wait without changing the protocol.")
        if time.monotonic() > deadline:
            raise TimeoutError("Formal evaluation did not finish before the case-analysis deadline.")
        time.sleep(10)
    extraction = read_json(ROOT / "data/features/extraction.json")
    if extraction["image_size"] != 128 or extraction["split_sha256"] != protocol["split_sha256"]:
        raise ValueError("Encoder resolution or split differs from the frozen case-preview protocol.")
    sources, hashes = load_predictions(args.evaluation, args.manifest)
    records = build_records(choose_cases(sources), sources, args.samples, args.manifest)
    document = {"analysis": "Descriptive post-hoc examples; fixed selection rules; no test-driven fitting", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "seed": 42, "label_order": list(LABELS), "protocol": protocol, "prediction_sha256": hashes, "evaluation_manifest_sha256": sha256(args.evaluation / "evaluation_manifest.json"), "population": population_summary(sources, args.evaluation), "cases": records, "figures": {"png": str(args.figures / "cases.png"), "pdf": str(args.figures / "cases.pdf")}}
    render_cases(records, args.samples, args.figures, extraction["image_size"])
    write_json(args.output, document)
    print(json.dumps({"case_analysis": str(args.output), "cases": [{key: record[key] for key in ("case", "demo_id", "true_class", "condition", "kind")} for record in records]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
