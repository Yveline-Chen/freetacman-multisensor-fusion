#!/usr/bin/env python3
"""Generate all report figures and compact tables from saved evaluation receipts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAIN = ["v", "t", "s", "late", "concat", "embrace", "gated"]
FUSION = ["late", "concat", "embrace", "gated"]
NAMES = {"v": "V-only", "t": "T-only", "s": "S-only", "late": "Late fusion", "concat": "Concat", "embrace": "EmbraceNet", "gated": "Quality gate", "equal": "Equal features", "gated_no_quality": "No quality", "gated_no_dropout": "No modality dropout", "vt": "V+T retrained", "v_first_frame": "V first frame"}
COLORS = {"v": "#4682B4", "t": "#A98432", "s": "#89939C", "late": "#906FB2", "concat": "#3D829C", "embrace": "#D17E45", "gated": "#177F71", "equal": "#546A8A", "gated_no_quality": "#678BA5", "gated_no_dropout": "#BC7258", "vt": "#9A91AA"}
LABELS = ["USB", "Drawer", "Pour", "Stir", "Wipe", "Hammer", "Unzip", "Toothpaste"]


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    aggregate = json.loads((args.evaluation / "aggregate.json").read_text())
    methods = aggregate["methods"]
    with (args.evaluation / "conditions.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    conditions = sorted({row["condition"] for row in records})
    clean_name = "clean" if "clean" in conditions else "missing_vts"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "figure.dpi": 120})

    def metric(method, condition, field="macro_f1"):
        obj = methods.get(method, {}).get("conditions", {}).get(condition, {}).get(field, {})
        return obj.get("mean"), obj.get("sample_std")

    def values(method, condition):
        mean, std = metric(method, condition)
        return (np.nan if mean is None else 100 * mean, 0 if std is None else 100 * std)

    def save(fig, name):
        fig.savefig(args.output / (name + ".pdf"))
        fig.savefig(args.output / (name + ".png"), dpi=180)
        plt.close(fig)

    rows = []
    for method in MAIN:
        mean, std = metric(method, clean_name)
        accuracy, acc_std = metric(method, clean_name, "accuracy")
        robust = methods[method].get("balanced_robustness_macro_f1", {})
        rows.append({"method": method, "name": NAMES[method], "macro_f1_mean": mean, "macro_f1_std": std, "accuracy_mean": accuracy, "accuracy_std": acc_std, "balanced_robustness_mean": robust.get("mean"), "balanced_robustness_std": robust.get("sample_std")})
    write_csv(args.output / "main_results.csv", list(rows[0]), rows)
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    y, err = zip(*(values(method, clean_name) for method in MAIN))
    ax.bar(np.arange(len(MAIN)), y, yerr=err, capsize=3, color=[COLORS[m] for m in MAIN], width=.65)
    ax.set_xticks(range(len(MAIN)), [NAMES[m] for m in MAIN], rotation=15, ha="right")
    ax.set_ylim(0, 106)
    ax.set_ylabel("Macro-F1 (%)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for index, value in enumerate(y):
        ax.text(index, value + err[index] + 1.2, f"{value:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "main_results")

    missing = [name for name in conditions if name.startswith("missing_") and name != "missing_vts"]
    order = {"vts": 0, "vt": 1, "vs": 2, "ts": 3, "v": 4, "t": 5, "s": 6}
    missing.sort(key=lambda x: order.get(x.removeprefix("missing_"), 99))
    if clean_name not in missing:
        missing = [clean_name] + missing
    matrix = np.array([[values(method, condition)[0] for condition in missing] for method in MAIN])
    fig, ax = plt.subplots(figsize=(8.1, 3.9))
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(missing)), ["VTS" if c == clean_name else c.removeprefix("missing_").upper() for c in missing])
    ax.set_yticks(range(len(MAIN)), [NAMES[m] for m in MAIN])
    ax.set_xlabel("Available modalities")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, "N/A" if not np.isfinite(value) else f"{value:.1f}", ha="center", va="center", fontsize=9, color="white" if value > 60 else "#172A3A")
    fig.colorbar(im, ax=ax, label="Macro-F1 (%)", pad=.02)
    fig.tight_layout()
    save(fig, "missing_modalities")

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.8), sharey=True)
    for ax, (modality, kind) in zip(axes.flat, [("v", "noise"), ("t", "noise"), ("v", "occ"), ("t", "occ")]):
        levels = [2, 5, 10] if kind == "noise" else [10, 30, 50]
        x = [0] + [value / 100 for value in levels]
        keys = [clean_name] + [f"{modality}_{kind}_{value:03d}" for value in levels]
        for method in FUSION:
            points = [values(method, c) for c in keys]
            ax.errorbar(x, [p[0] for p in points], yerr=[p[1] for p in points], color=COLORS[method], marker="o", capsize=2, label=NAMES[method], linewidth=1.7, markersize=4)
        ax.set_title(("Scene" if modality == "v" else "Tactile") + (" Gaussian noise" if kind == "noise" else " persistent occlusion"))
        ax.set_xlabel("Noise standard deviation" if kind == "noise" else "Occluded area fraction")
        ax.set_ylim(80, 102)
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Macro-F1 (%)")
    axes[1, 0].set_ylabel("Macro-F1 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.035))
    fig.tight_layout()
    save(fig, "pixel_robustness")

    shifts = ["m2", "m1", "zero", "p1", "p2"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.0), sharey=True)
    for ax, family, title in zip(axes, ("temporal_mismatch", "temporal_common_control", "temporal_t_only_control"), ("Relative tactile shift", "Common-window control", "T-only window control")):
        selected_methods = ["t", "gated"] if family == "temporal_t_only_control" else FUSION
        for method in selected_methods:
            points = [values(method, f"{family}_{shift}") for shift in shifts]
            ax.errorbar(range(-2, 3), [v[0] for v in points], yerr=[v[1] for v in points], color=COLORS[method], marker="o", capsize=2, label=NAMES[method], linewidth=1.5, markersize=4)
        ax.set_title(title)
        ax.set_xticks(range(-2, 3))
        ax.set_xlabel("Sample-position offset")
        ax.grid(alpha=.2)
        ax.set_ylim(60, 102)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "temporal_controls")

    # Seed 42 is declared in advance for confusion matrices and descriptive weights.
    confusion = []
    for method in ("v", "gated"):
        path = args.evaluation / method / "seed_42" / (clean_name + ".json")
        if not path.exists():
            continue
        receipt = json.loads(path.read_text())
        cm = receipt.get("confusion_matrix", receipt.get("metrics", {}).get("confusion_matrix"))
        if cm is not None:
            confusion.append((method, np.asarray(cm)))
    if confusion:
        fig, axes = plt.subplots(1, len(confusion), figsize=(8.2, 3.5), squeeze=False)
        for ax, (method, cm) in zip(axes.flat, confusion):
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=12)
            ax.set_title(NAMES[method] + ", seed 42")
            ax.set_xticks(range(8), LABELS, rotation=50, ha="right", fontsize=8)
            ax.set_yticks(range(8), LABELS, fontsize=8)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            for i in range(8):
                for j in range(8):
                    if cm[i, j]:
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 6 else "#172A3A")
        fig.tight_layout()
        save(fig, "confusion")

    ablations = [m for m in ("gated", "equal", "gated_no_quality", "gated_no_dropout", "vt") if m in methods]
    fig, ax = plt.subplots(figsize=(8.0, 3.3))
    x = np.arange(len(ablations))
    ax.bar(x - .18, [values(m, clean_name)[0] for m in ablations], .35, yerr=[values(m, clean_name)[1] for m in ablations], capsize=3, color="#177F71", label="Clean")
    robust_values = [methods[m].get("balanced_robustness_macro_f1", {}).get("mean") for m in ablations]
    robust_std = [methods[m].get("balanced_robustness_macro_f1", {}).get("sample_std") for m in ablations]
    ax.bar(x + .18, [np.nan if a is None else a * 100 for a in robust_values], .35, yerr=[0 if a is None else a * 100 for a in robust_std], capsize=3, color="#9DBCB7", label="Balanced robustness")
    ax.set_xticks(x, [NAMES[m] for m in ablations], rotation=14, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Macro-F1 (%)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "ablations")

    weight_conditions = [clean_name, "v_noise_010", "t_noise_010", "v_occ_050", "t_occ_050"]
    weight_rows = []
    for condition in weight_conditions:
        samples = []
        for seed in (42, 43, 44):
            path = args.evaluation / "gated" / f"seed_{seed}" / (condition + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as source:
                    samples.append(np.nanmean(source["weights"], axis=(0, 1)))
        if samples:
            weight_rows.append({"condition": condition, **dict(zip(("V", "T", "S"), np.mean(samples, axis=0).tolist()))})
    if weight_rows:
        write_csv(args.output / "gate_weights.csv", ["condition", "V", "T", "S"], weight_rows)
        fig, ax = plt.subplots(figsize=(7.8, 2.7))
        bottom = np.zeros(len(weight_rows))
        for name, color in zip(("V", "T", "S"), ("#4682B4", "#B48D38", "#759287")):
            y = [row[name] for row in weight_rows]
            ax.barh(range(len(y)), y, left=bottom, label=name, color=color)
            for i, value in enumerate(y):
                if value > .06:
                    ax.text(bottom[i] + value / 2, i, f"{value:.2f}", ha="center", va="center", fontsize=9, color="white")
            bottom += y
        ax.set_yticks(range(len(weight_rows)), [row["condition"].replace("_", " ") for row in weight_rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Mean learned gate weight over test demonstrations, time and seeds")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18), frameon=False)
        fig.tight_layout()
        save(fig, "gate_weights")

    # Export a compact, exact input for the report and presentation builders.
    content = {"source": "results/evaluation/aggregate.json", "main": rows, "condition_names": conditions, "clean_condition": clean_name, "method_names": NAMES, "gate_weights": weight_rows, "aggregate": aggregate}
    (args.output / "presentation_data.json").write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    print(f"Wrote measured figures and tables to {args.output}")


if __name__ == "__main__":
    main()
