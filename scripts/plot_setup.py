#!/usr/bin/env python3
"""Create precise method diagram and training-example evidence figures."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
SLIDE_ASSETS = ROOT / "artifacts/slide_assets"
SLIDE_ASSETS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "savefig.bbox": "tight"})
manifest = json.loads((ROOT / "manifests/splits.json").read_text())
labels = manifest.get("classes", ["UsbPlug", "PullDrawer", "PourWater", "Stir", "WipeBoard", "Hammer", "Unzip", "SqueezeToothpaste"])
examples = [next(row for row in manifest["demos"] if row["label"] == label and row["split"] == "train") for label in range(8)]
fig, axes = plt.subplots(4, 7, figsize=(10.0, 6.5), gridspec_kw={"width_ratios": [1, 1, 1, .55, 1, 1, 1]})
for empty in axes[:, 3]:
    empty.axis("off")
for i, item in enumerate(examples):
    with np.load(ROOT / "data/samples" / (item["demo_id"] + ".npz"), allow_pickle=False) as source:
        frames = source["frames"][8]
    for camera in range(3):
        ax = axes[i % 4, (i // 4) * 4 + camera]
        ax.imshow(frames[camera])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i % 4 == 0:
            ax.set_title(["V: camera3", "T1: camera1", "T2: camera2"][camera], fontsize=12)
        if camera == 0:
            ax.set_ylabel(item["task"].replace("SqueezeToothpaste", "Squeeze\nToothpaste"), fontsize=12)
        Image.fromarray(frames[camera]).save(SLIDE_ASSETS / f"{item['task']}_camera{camera}.png")
fig.subplots_adjust(wspace=.03, hspace=.06)
fig.savefig(OUT / "dataset_examples.pdf")
fig.savefig(OUT / "dataset_examples.png", dpi=180)
plt.close(fig)
(SLIDE_ASSETS / "selection.json").write_text(json.dumps({"rule": "First training demonstration of each class in frozen manifest, sampled position8", "examples": examples}, indent=2) + "\n")

fig, ax = plt.subplots(figsize=(7.4, 5.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.6)
ax.axis("off")
def box(x, y, w, h, text, color="#E6F1F0"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.07,rounding_size=.06", linewidth=.8, facecolor=color, edgecolor="#607785")
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "#334C5B"})
for y, title, representation, color in [(5.1, "Scene V\n16 RGB frames", "Frozen ResNet18\n512 → 128", "#E5EEF8"), (3.4, "Tactile T\n16 paired RGB frames", "Shared ResNet18\n1024 → 128", "#F7F0DF"), (1.7, "State S\n16 relative vectors", "Learned projection\n7 → 128", "#E8EEE9")]:
    box(.15, y, 2.35, .95, title, color)
    box(3.0, y, 2.5, .95, representation, color)
    arrow(2.55, y + .475, 2.9, y + .475)
    arrow(5.55, y + .475, 6.45, 3.85)
box(6.55, 3.35, 2.9, 1.0, "Masked quality gate\nWeighted sum, 128 dims")
box(6.55, 1.55, 2.9, 1.0, "GRU, hidden size 128\nOrdered 16-step sequence")
box(6.55, .05, 2.9, .75, "Linear classifier, 8 classes")
arrow(8, 3.25, 8, 2.68)
arrow(8, 1.45, 8, .9)
box(.15, .05, 5.35, .85, "Observed quality + sensor availability\n5 quality values per modality; no corruption labels", "#F1F3F4")
ax.annotate("", xy=(6.55, 3.6), xytext=(5.58, .48), arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "#334C5B", "connectionstyle": "angle,angleA=0,angleB=-90,rad=5"})
fig.savefig(OUT / "architecture.pdf")
fig.savefig(OUT / "architecture.png", dpi=180)
plt.close(fig)
print("Saved verified training examples and architecture")
