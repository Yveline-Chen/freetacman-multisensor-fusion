#!/usr/bin/env python3
"""Generate final IEEE result fragments from frozen measured experiment outputs.

This script performs reporting only: no training, inference, checkpoint selection,
or modification of experiment predictions/configurations occurs.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/generated"
NAMES = {"v": "V-only", "t": "T-only", "s": "S-only", "late": "Late Fusion", "concat": "Concat", "embrace": "EmbraceNet", "gated": "Quality gate", "equal": "Equal features", "gated_no_quality": "Gate, no quality", "gated_no_dropout": "Gate, no dropout", "vt": "V+T retrained"}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def cell(stat, digits=2):
    if stat["mean"] is None:
        return "N/A"
    return f"${100 * stat['mean']:.{digits}f} \\pm {100 * stat['sample_std']:.{digits}f}$"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    aggregate = read("results/evaluation/aggregate.json")
    first = read("results/first_frame_diagnostic/aggregate.json")
    efficiency = read("results/efficiency.json")
    cached = read("results/evaluation/cached_efficiency.json")
    audit = read("manifests/audit.json")
    formal = read("results/validation/formal_output_audit.json")
    cases = read("results/cases.json")
    methods = aggregate["methods"]
    assert aggregate["seeds"] == [42, 43, 44] and audit["passed"]
    assert formal["status"] == "passed" and not formal["confirmed_defects"]
    assert efficiency["batch_size"] == 1 and efficiency["threads"] == 2
    metric = lambda method, condition="clean": methods[method]["conditions"][condition]["macro_f1"]
    value = lambda method, condition="clean": metric(method, condition)["mean"] * 100
    main_methods = aggregate["main_methods"]

    main_rows = []
    for m in main_methods:
        c = methods[m]["conditions"]["clean"]
        main_rows.append(f"{NAMES[m]} & {cell(c['accuracy'])} & {cell(c['macro_f1'])} & {cell(methods[m]['balanced_robustness_macro_f1'])} \\" + chr(92))
    main_table = r"""\begin{table}[t]\centering\small
\caption{Main results (\%, mean $\pm$ sample SD over three seeds). $R$ requires all 18 degraded conditions; unimodal coverage is incomplete.}\label{tab:main}
\setlength{\tabcolsep}{3pt}\begin{tabular}{lccc}\toprule
Method & Accuracy & Macro-F1 & Balanced $R$\\\midrule
""" + "\n".join(main_rows) + r"""
\bottomrule\end{tabular}\end{table}
"""

    missing_rows = []
    for m in ["late", "concat", "embrace", "gated"]:
        values = [cell(metric(m, "clean"))] + [cell(metric(m, "missing_" + k)) for k in ["vt", "vs", "ts", "v", "t", "s"]]
        missing_rows.append(NAMES[m] + " & " + " & ".join(values) + r" \\")
    missing_table = r"""\begin{table*}[t]\centering\small
\caption{Missing-modality Macro-F1 (\%). Column letters denote \textnormal{available} inputs. The full gate's S-only result is the main failure despite correct masking.}\label{tab:missing}
\setlength{\tabcolsep}{4pt}\begin{tabular}{lccccccc}\toprule
Method & VTS & VT & VS & TS & V & T & S\\\midrule
""" + "\n".join(missing_rows) + r"""
\bottomrule\end{tabular}\end{table*}
"""

    combined_rows = [NAMES[m] + " & " + cell(metric(m, "combined_v_occ030_s_missing")) + " & " + cell(metric(m, "combined_v_missing_t_noise005")) + r" \\" for m in ["late", "concat", "embrace", "gated"]]
    combined_table = r"""\begin{table}[t]\centering\small
\caption{Combined-degradation Macro-F1 (\%). A: V occlusion30\% with S absent. B: V absent with T noise0.05.}\label{tab:combined}
\begin{tabular}{lcc}\toprule Method & A & B\\\midrule
""" + "\n".join(combined_rows) + r"""
\bottomrule\end{tabular}\end{table}
"""

    ablation_rows = []
    for m in ["gated", "equal", "gated_no_quality", "gated_no_dropout", "vt"]:
        ablation_rows.append(NAMES[m] + " & " + cell(methods[m]["balanced_robustness_macro_f1"]) + " & " + cell(metric(m, "missing_s")) + " & " + cell(metric(m, "v_occ_050")) + " & " + cell(metric(m, "combined_v_missing_t_noise005")) + r" \\")
    ablation_table = r"""\begin{table*}[t]\centering\small
\caption{Retrained ablations (Macro-F1\%). All have100\% clean F1. V+T lacks S-only coverage, so its full balanced score is N/A rather than an incomparable partial average.}\label{tab:ablation}
\begin{tabular}{lcccc}\toprule Variant & Balanced $R$ & S-only & V occlusion50\% & V absent + T noise0.05\\\midrule
""" + "\n".join(ablation_rows) + r"""
\bottomrule\end{tabular}\end{table*}
"""

    efficiency_rows = []
    for m in main_methods:
        item = efficiency["measurements"][m]
        train = methods[m]["training_seconds"]
        full = item["full_from_sampled_frames"]
        cls = item["cached_tensor_classifier"]
        fusion = cached["measurements"][m]["isolated_fusion_per_demo_ms_median"]
        efficiency_rows.append(f"{NAMES[m]} & {item['trainable_parameters']/1000:.1f} & {item['unique_total_parameters']/1e6:.3f} & ${train['mean']:.2f}\\pm{train['sample_std']:.2f}$ & {full['median_ms']:.2f}/{full['p95_ms']:.2f} & {cls['median_ms']:.3f} & {fusion:.4f} \\" + chr(92))
    efficiency_table = r"""\begin{table*}[t]\centering\small
\caption{CPU efficiency. Full/cached latencies use batch1 (ms/demo); full median/p95 starts from already decoded sampled frames. Isolated fusion is batch32 amortized ms/demo and is not a batch1 latency. Train time is mean$\pm$SD seconds; Late sums its three reused branches.}\label{tab:efficiency}
\begin{tabular}{lrrrrrr}\toprule
Method & Trainable k & Total M & Train s & Full median/p95 & Cached B1 & Fusion B32\\\midrule
""" + "\n".join(efficiency_rows) + r"""
\bottomrule\end{tabular}\end{table*}
"""

    first_f1 = first["methods"]["v_first_frame"]["conditions"]["clean"]["macro_f1"]
    extraction = read("data/features/extraction.json")
    extract_seconds = sum(v["seconds"] for v in extraction["conditions"].values())
    rss = [read(f"results/runs/{m}/seed_{seed}/run.json")["process_peak_rss_mb"] for m in methods if m != "late" for seed in [42, 43, 44]]
    # Preserve exact report inputs in a compact, hash-linked receipt.
    sources = ["results/evaluation/aggregate.json", "results/first_frame_diagnostic/aggregate.json", "results/efficiency.json", "results/evaluation/cached_efficiency.json", "results/cases.json", "manifests/audit.json", "results/validation/formal_output_audit.json", "data/features/extraction.json"]
    (OUT / "report_evidence.json").write_text(json.dumps({"sources_sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}, "unit": "Percent unless time or parameter units are specified", "first_frame_macro_f1": first_f1, "extraction_seconds": extract_seconds, "process_lifetime_peak_rss_mb_range": [min(rss), max(rss)], "no_new_model_fitting": True}, indent=2) + "\n")

    macros = r"""\renewcommand{\ReportBuildStatus}{}
\renewcommand{\MeasuredAbstract}{All fusion methods and the visual model reach100\% clean Macro-F1, but this ceiling does not predict robustness. Late Fusion obtains99.85\% balanced robustness, compared with94.26\% for the proposed gate. The gate falls to37.81\% with only state available, whereas independently trained S-only reaches97.91\%. A separately trained first-frame visual model reaches99.65\%, indicating that static appearance already explains much of this split. The results support complementary sensing under visual corruption, but do not establish a general advantage for dynamic quality weighting.}
\renewcommand{\RepositoryURL}{\url{https://github.com/Yveline-Chen/freetacman-multisensor-fusion}}
"""
    (OUT / "report_macros.tex").write_text(macros, encoding="utf-8")

    results = main_table + missing_table + r"""
\subsection{Clean recognition and the appearance ceiling}
Table~\ref{tab:main} shows100\% clean Accuracy and Macro-F1 for V-only and all four main fusion methods. T-only reaches99.30\% F1 and S-only97.91\%; the clean comparison therefore establishes no improvement over V-only. The separately retrained first-frame visual diagnostic reaches99.65$\pm$0.60\% F1 (99.65$\pm$0.60\% accuracy). Much of this demonstration split can be recognized from initial appearance; high scores do not prove contact or temporal reasoning.

\subsection{Missing inputs determine the robustness ranking}
Late Fusion achieves99.85$\pm$0.03\% balanced robustness, above the gate's94.26$\pm$0.86\%, EmbraceNet's93.39$\pm$2.06\% and Concat's92.67$\pm$1.07\%. Missing/noise/occlusion family means are99.54/100/100\% for Late Fusion and85.11/99.37/98.30\% for the gate. Thus missingness, rather than the single-stream pixel tests, dominates the gap.

Table~\ref{tab:missing} exposes the failure: the gate obtains37.81$\pm$14.13\% with only S, versus97.91\% for S-only and Late Fusion. It also loses16.37 points when only T remains. Its missing weights are nevertheless exactly zero and its S-only weight exactly one. The problem is not mask normalization. Training dropped exactly one of three modalities and never exposed one-modality inputs; a representation/classifier learned mainly in mixtures need not behave like a separately trained unimodal model. This is a plausible explanation, not a tested causal attribution.

\begin{figure*}[t]\centering\includegraphics[width=0.96\textwidth]{pixel_robustness.pdf}
\caption{Pixel-degradation curves, three-seed mean$\pm$sample SD. V or both T views are corrupted before encoding. Healthy modalities remain available. Full condition results, including unimodal N/A cells, are archived.}\label{fig:pixel}\end{figure*}

\subsection{Pixel and combined degradations}
At V occlusion50\%, V-only falls to38.83$\pm$2.58\% F1; the gate retains93.29$\pm$3.30\%, and Late Fusion100\% (Fig.~\ref{fig:pixel}). T-only reaches13.52$\pm$4.12\% at T noise0.10 and23.62$\pm$9.19\% at T occlusion50\%. Other modalities compensate: the gate and Late Fusion remain at100\% on both conditions. These comparisons support complementary sensing, not superiority of the gate over every fusion baseline.
""" + combined_table + r"""
Combined degradation is harder (Table~\ref{tab:combined}). Removing V while adding T noise0.05 reduces gate F1 to54.29$\pm$17.14\%, while Late Fusion retains98.96$\pm$1.04\%. In contrast, V occlusion30\% with S absent leaves the gate at97.21\%. Availability masks alone therefore do not guarantee robust use of degraded remaining sensors.

\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{report_temporal.pdf}
\caption{Tactile-relative offsets and window controls, always12 steps. Left: four fusion methods. Right: selected common-window controls and the independently trained T-only model on the shifted tactile window. Offsets denote progress samples, not milliseconds.}\label{fig:temporal}\end{figure*}

\subsection{Temporal offsets require content controls}
Gate, Concat and Late Fusion stay at100\% for all relative offsets; EmbraceNet varies from98.95 to99.30\% (Fig.~\ref{fig:temporal}). This limited sensitivity is not evidence of exact synchronization. Moving all modalities together gives gate98.26\% at offsets$-2,-1$ versus100\% at0; the T-only shifted-window control ranges91.86--99.65\% with97.88\% at0. Changes in the selected event content can therefore exceed the measured effect of relative alignment on this easy recognition split.
""" + ablation_table + r"""
\subsection{Ablations provide mixed evidence}
Explicit quality improves mean balanced F1 by1.28 points over the quality-free gate, and modality dropout by0.96 points over no dropout. Neither establishes statistical significance from three seeds. Equal feature weighting reaches94.76\%, exceeding the full gate by0.50 points (Table~\ref{tab:ablation}); dynamic weighting is not uniformly beneficial. Removing S and retraining lowers V-occlusion50\% F1 from93.29 to87.45\% and combined-B F1 from54.29 to35.52\%. State can help in mixtures even though the full gate's S-only generalization is poor.

\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{report_diagnostics.pdf}
\caption{Left: gate confusion matrix with only S, seed42; the clean gate matrix has12 correct examples per class and no off-diagonal entries. Right: gate weights averaged over test sequences and three seeds, illustrating responses rather than calibrated reliability.}\label{fig:diagnostics}\end{figure*}

\subsection{Weights and selected successes/failures}
Mean V weight falls from0.437 clean to0.219 under V occlusion50\%; mean T weight falls from0.369 to0.176 under T noise0.10 (Fig.~\ref{fig:diagnostics}). Such responses do not guarantee correct decisions. Three distinct seed42 cases follow rules declared before formal aggregation; they are descriptive, not success-rate estimates.

For \texttt{SqueezeToothpaste\_143}, occlusion50\% makes V-only predict WipeBoard, while the gate remains correct with true-class probability0.765; its V/T weights change0.473/0.413 to0.099/0.716. Across all96 seed42 examples in this condition, the gate is correct on93 and V-only on43;51 are gate-correct/V-wrong, but one reverses that pattern.

Two failures delimit this benefit. For \texttt{SqueezeToothpaste\_92}, the same occlusion makes the gate predict Stir: true-class probability falls0.816 to0.223 despite lowering V weight0.509 to0.129; Concat remains correct. For \texttt{Unzip\_111}, V absence plus T noise0.05 produces a confident wrong Stir prediction (0.587), with true-class probability0.305. These selected errors and the full-population tables prevent a favorable weight trace from being treated as causal or reliable evidence by itself.
""" + efficiency_table + r"""
\subsection{Efficiency and reproducibility cost}
Table~\ref{tab:efficiency} separates inference boundaries. The gate has307,401 trainable and11,483,913 unique total parameters, counting the frozen encoder once. Batch1 sampled-frame inference takes427.78ms median (522.58ms p95), versus0.743ms for prepared cached tensors. Late Fusion uses more trainable parameters and a2.224ms cached classifier, yet418.09ms full median; image encoding dominates and small full-pipeline differences should not be overinterpreted.
""" + f"\nThe clean feature cache costs{extraction['conditions']['clean']['seconds']:.2f}s; all13 caches cost{extract_seconds:.2f}s ({extract_seconds/60:.2f}min) at six threads. Fusion training then takes only a few seconds per seed. Every training run records the same {max(rss):.1f} MiB process-lifetime RSS high-water mark, inherited from shared caches and earlier runs; this is not isolated per-model peak memory. GPU peak memory is N/A. Full latency starts after video decoding, temporal sampling and relative-pose conversion, so it must not be described as end-to-end camera latency.\n"
    (OUT / "results.tex").write_text(results, encoding="utf-8")

    discussion = r"""The three research questions have different answers. Fusion does not improve clean F1 over the perfect visual baseline, but healthy modalities substantially compensate for severe visual corruption. The proposed gate is competitive with learned Concat and EmbraceNet on the balanced score, yet loses decisively to probability averaging and slightly to equal feature weights. The evidence therefore supports complementary information without a general advantage for the dynamic gate.

Two protocol limitations plausibly contribute. First, exactly-one-modality dropout covers full and two-modality patterns but not the single-modality conditions that expose the largest failures. Second, clean validation saturates early: every gated run selects epoch1 under the predeclared earliest-tie rule (all train for9 epochs); V-only also selects epoch1, while S-only selects8/12/12. Clean-only selection may favor an early checkpoint before robustness develops. These observations are descriptive; no alternative checkpoint or training scheme was selected after seeing test results.
"""
    conclusion = r"""On the fixed FreeTacMan eight-task split, clean recognition is nearly saturated and first-frame vision already reaches99.65\% F1. Multimodal observations provide substantial protection against corrupted image streams, but simple Late Fusion is the strongest evaluated robustness baseline at99.85\%, above the quality gate's94.26\%. The gate's37.81\% S-only result, despite a97.91\% independently trained state model, shows that correct availability masking does not ensure missing-pattern generalization. Future improvements require new prespecified training/selection experiments and held-out evidence, rather than interpreting dynamic weights alone as proof of robust sensing.
"""
    (OUT / "discussion_findings.tex").write_text(discussion, encoding="utf-8")
    (OUT / "conclusion.tex").write_text(conclusion, encoding="utf-8")

    # Publication-sized plots with legible labels at full IEEE text width.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    figdir = ROOT / "results/figures"
    offsets = [-2, -1, 0, 1, 2]
    ds = ["m2", "m1", "zero", "p1", "p2"]
    colors = {"late": "#24364B", "concat": "#1D8A99", "embrace": "#B8791E", "gated": "#8C4BA6", "t": "#D26D32"}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.6))
    for m in ["late", "concat", "embrace", "gated"]:
        y = [value(m, "temporal_mismatch_" + d) for d in ds]
        axes[0].plot(offsets, y, marker="o", ms=4, color=colors[m], label=NAMES[m], linestyle={"late":"-", "concat":":", "embrace":"--", "gated":"-."}[m])
    controls = [("gated", "temporal_common_control", "Gate: common window"), ("embrace", "temporal_common_control", "EmbraceNet: common"), ("t", "temporal_t_only_control", "T-only: shifted window")]
    for m, family, label in controls:
        axes[1].plot(offsets, [value(m, family + "_" + d) for d in ds], marker="o", ms=4, color=colors[m], label=label)
    for ax in axes:
        ax.set_xticks(offsets); ax.set_xlabel("Offset (sample positions)"); ax.set_ylabel("Macro-F1 (%)"); ax.grid(alpha=.2); ax.set_ylim(89,101)
        ax.legend(fontsize=7.8, loc="lower right", frameon=False)
    axes[0].set_title("Relative tactile shift (12 steps)"); axes[1].set_title("Content-window controls (12 steps)")
    fig.tight_layout();fig.savefig(figdir/"report_temporal.pdf");fig.savefig(figdir/"report_temporal.png",dpi=180);plt.close(fig)

    receipt = read("results/evaluation/gated/seed_42/missing_s.json")
    cm = np.asarray(receipt.get("confusion_matrix", receipt.get("metrics", {}).get("confusion_matrix")))
    assert cm.shape == (8,8)
    labels = ["USB", "Drawer", "Pour", "Stir", "Wipe", "Hammer", "Unzip", "Paste"]
    conditions = ["clean", "v_occ_050", "t_noise_010", "combined_v_missing_t_noise005"]
    weight_means = []
    for c in conditions:
        seed_means=[]
        for seed in [42,43,44]:
            with np.load(ROOT/f"results/evaluation/gated/seed_{seed}/{c}.npz",allow_pickle=False) as data:seed_means.append(data["weights"].mean(axis=(0,1)))
        weight_means.append(np.mean(seed_means,axis=0))
    fig, axes = plt.subplots(1,2,figsize=(7.15,3.1),gridspec_kw={"width_ratios":[1.0,1.2]})
    axes[0].imshow(cm,cmap="Blues",vmin=0,vmax=12)
    axes[0].set_xticks(range(8),labels,rotation=45,ha="right",fontsize=8);axes[0].set_yticks(range(8),labels,fontsize=8)
    axes[0].set_xlabel("Predicted");axes[0].set_ylabel("True");axes[0].set_title("Gate with only S (seed 42)")
    for i in range(8):
        for k in range(8):
            if cm[i,k]:axes[0].text(k,i,str(cm[i,k]),ha="center",va="center",fontsize=8,color="white" if cm[i,k]>6 else "#172A3A")
    w=np.asarray(weight_means);bottom=np.zeros(len(w))
    for k,(label,color) in enumerate(zip(["V","T","S"],["#3278A6","#E09537","#459966"])):
        axes[1].bar(range(len(w)),w[:,k],bottom=bottom,label=label,color=color,width=.65);bottom+=w[:,k]
    axes[1].set_xticks(range(4),["Clean","V occ.50%","T noise.10","No V +\nT noise.05"],fontsize=8);axes[1].set_ylabel("Mean modality weight");axes[1].set_ylim(0,1.14);axes[1].legend(ncol=3,frameon=False,fontsize=9,loc="upper center");axes[1].set_title("Observed gate responses")
    fig.tight_layout();fig.savefig(figdir/"report_diagnostics.pdf");fig.savefig(figdir/"report_diagnostics.png",dpi=180);plt.close(fig)
    # Keep technical numbers separated from prose while preserving identifiers.
    words = "all|All|the|The|at|to|from|with|of|and|is|has|in|for|by|over|only|than|after|before|epoch|seed|seeds|batch|Batch|probability|noise|occlusion|Occlusion|costs|takes|reaches|retains|obtains|achieves|versus|contains|yielding|are|shows|gate|Fusion|reach|a|yet|have|always|on|change|falls|weight|loses|ranges|selects|pinned|into|Across|cost"
    for fragment in OUT.glob("*.tex"):
        text = fragment.read_text()
        text = re.sub(r"\b(" + words + r")(?=\d)", r"\1 ", text)
        text = re.sub(r"([A-Za-z]+'s)(?=\d)", r"\1 ", text)
        text = re.sub(r"(\d)(ms|MiB|min|s|pixels|points|epochs|threads|models)\b", r"\1 \2", text)
        text = re.sub(r";(?=\d)", "; ", text)
        text = text.replace("[t]", "[!t]")
        fragment.write_text(text)
    print(json.dumps({"generated_fragments": [p.name for p in OUT.glob('*.tex')], "evidence_receipt": str(OUT/'report_evidence.json'), "training_outputs_modified": False}))


if __name__ == "__main__":
    main()
