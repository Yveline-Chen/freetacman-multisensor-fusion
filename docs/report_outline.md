# Report and presentation plan

This outline is a writing plan, not a results draft. Fill result-dependent content from saved metrics, predictions and timing receipts only. Report text, slides and repository figures must agree. The accepted full protocol is `protocol.md`.

## 1. Editable author metadata

The user is first author; **陈亿林** is a proposed name from prior project context, not independently confirmed in the current task. The other three names, affiliations, student IDs, course code and verified contributions have not been supplied. Keep these statuses in the canonical `configs/submission_metadata.json`. Do not write fictional names or claim that a planned division of labor occurred. A suitable report note is: “The first-author name remains to be confirmed; remaining team metadata and verified individual contributions are to be completed by the authors.” Remove that administrative note only after the metadata is supplied.

Until names are confirmed, use **Course project team** and **Author metadata to be completed** in the report author block, and **课程项目汇报** on the deck cover. The unverified proposed name stays only in metadata. The report may use English prose with a Chinese author-name glyph block when confirmed names are supplied. The 12-slide presentation is in Chinese. A concise English report title is **Quality-Aware Visual–Tactile–State Fusion for Manipulation Recognition under Missing and Degraded Observations**; use the Chinese project title in the deck.

## 2. IEEE report: target 8–9 pages

Use the genuine IEEEtran conference class at 10 points and two columns. Do not add blank pages or enlarge figures merely to hit the page count. Eight to nine substantive pages can include references, unless the course's original instructions explicitly say otherwise. Page allocations below are approximate because typesetting and actual findings determine placement.

| Section | Approximate space | Required content and evidence |
|---|---:|---|
| Title, authors, abstract, contribution statement | 0.6 page | Actual scope, data scale and measured findings; avoid prospective claims phrased as results |
| I. Introduction | 0.7 page | Contact-rich recognition; missing/degraded sensors; three research questions; precise implemented contributions |
| II. Related work | 0.6 page | FreeTacMan, ResNet features, temporal recognition, EmbraceNet, scope of adaptation; primary citations |
| III. Data and task | 1.0 page | Eight labels, actual sample counts, pinned source, split integrity, cameras, state fields, normalized progress and leakage controls |
| IV. Method | 1.1 pages | Shared encoders/projections, observed quality schema, masked gate equations, GRU, dropout; compact structure diagram |
| V. Experimental setup | 0.9 page | Seven main methods, four ablations, three seeds, validation selection, full corruption protocol, metrics and CPU environment |
| VI. Results | 2.3–2.8 pages | Main comparison, missingness, noise/occlusion, temporal controls, combined conditions, ablations, efficiency, examples |
| VII. Discussion and conclusion | 0.6 page | Evidence-supported findings, failures, static-appearance confound, split/alignment limitations, future work |
| References | 0.5–0.7 page | Dataset, official baseline, model/optimizer and software sources |

### Essential table and figure content

- **Data table:** class-wise actual train/validation/test counts; audit issues summarized in text.
- **Multimodal examples:** one real representative demonstration per class with scene and both tactile frames; class names and cameras labeled.
- **Method diagram:** V/T/S input sequences, frozen encoders, projected features, observed quality/availability, gate, GRU, prediction. Show that the two tactile cameras form one T branch.
- **Main table:** seven methods, clean Accuracy and Macro-F1 as mean ± sample SD over three training seeds. State whether values are percent or fractions.
- **Missing-modality table/plot:** all seven combinations, method-appropriate N/A values, same mask information.
- **Noise/occlusion curves:** independently labeled corrupted modality and severity; a common clean reference; axes and error-band definition.
- **Temporal plot:** 12-step reference plus tactile-relative shift and common-window/T-only controls; x-axis in sample positions.
- **Ablation table:** full method and all four retrained variants; avoid confusing V+T retraining with missing-S inference.
- **Efficiency table:** actual CPU hardware, unique/trainable parameters, training time, complete inference, cached inference, fusion time and memory measurement definitions.
- **Interpretability/case panel:** gate response under degradation and selected successes/failures; do not call weights causal sensor importance.
- **Combined-condition table and family summary:** individual conditions plus balanced robustness and worst-condition result; include exact aggregation definition.

Use figures and tables at their natural reading size. Wider robustness panels may span both columns. Avoid repeating full numerical tables in prose; explain the largest consistent effects, where uncertainty overlaps and where the hypothesis fails. Every result sentence must identify the relevant condition and measured quantity.

### Result-writing checks

1. Does the normal-condition winner also win the balanced robustness summary? If not, explain the tradeoff without choosing a favorable metric after seeing results.
2. Are gains consistent across seeds and task classes, or concentrated in one class/condition?
3. Do quality-free gating and concatenation with quality isolate the contribution of explicit quality information?
4. Does removing modality dropout worsen missing-modality robustness, and is any clean-performance cost observable?
5. Do temporal controls support a claim about cross-modal alignment, or mainly reflect changed content windows?
6. Do visual accuracy and the optional first-frame diagnostic suggest static object/background shortcuts?
7. Is the full pipeline cost distinguished from the cheap cached classifier?

If an experiment is incomplete, state it explicitly and omit unsupported claims. Do not fill tables with expected trends.

## 3. Chinese deck: exactly 12 slides

Use a 16:9 canvas and restrained scientific styling. Keep visible slide text concise, with explanations, metric definitions and citations in speaker notes. Chinese typography should use Noto Sans CJK SC or another verified installed Chinese font. Main scientific charts come from saved result files; native editable titles, labels and tables are preferred.

| Slide | Chinese title | Main point and content |
|---:|---|---|
| 1 | 面向退化观测的多传感器操作识别 | Full project title, 课程项目汇报, editable team metadata, FreeTacMan source |
| 2 | 研究问题与评价目标 | Recognition task; three research questions; robustness is evaluated, not presumed |
| 3 | FreeTacMan 与八类操作 | Real eight-class sample grid and actual dataset/split counts |
| 4 | 三模态输入与数据处理 | V + two-camera T + relative S; 16 progress samples; split and train-only normalization |
| 5 | 统一的时序识别结构 | Compact model diagram; frozen shared ResNet18 and lightweight temporal head |
| 6 | 质量感知门控与模态丢弃 | Masked gate equation, observed quality inputs, missingness weights, training dropout |
| 7 | 基线与公平实验设置 | Seven methods, three seeds, shared features/split/augmentation, validation criterion |
| 8 | 正常观测下的识别结果 | Main results chart/table, confusion matrix insight, uncertainty explained |
| 9 | 模态缺失时的表现 | Seven combinations; largest measured losses and compensation patterns |
| 10 | 噪声、遮挡与时间错位 | Compact curves with clear axes; 12-step temporal controls; combined-condition callout |
| 11 | 消融、效率与典型案例 | Main ablation finding, honest CPU latency breakdown, gate response or failure case |
| 12 | 结论、局限与复现入口 | Measured answers to research questions, key limitations, GitHub/quick-demo link, verified contributions only |

Do not put dense complete tables on the slide when the corresponding chart communicates the comparison. Use a consistent color for each method and distinct visual treatment for the proposed gate. Give visual severity axes their actual units; indicate that sample-offset curves are not millisecond synchronization measurements. Keep the first-author and missing metadata treatment consistent with the report.

## 4. Artifact construction and quality assurance

The presentation implementation uses JavaScript ES modules with `@oai/artifact-tool`, as required by the available Presentations skill. Do not use `python-pptx`. The primary runtime paths are:

```text
/opt/codex/runtimes/codex-primary-runtime/dependencies/node/bin/node
/opt/codex/runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/docs/presentations/API_QUICK_START.md
/opt/codex/runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/docs/presentations/api/API_DOCS.md
```

Create a private build directory and link its `node_modules` to the runtime's provided `node_modules`; use the provided Node binary. Artifact-tool coordinates and bare numeric text sizes use CSS pixels at 96 DPI. Use a point-unit string such as `"20pt"` when specifying point sizes. Read the skill's finalization guidance before exporting the finished deck.

After building, render every report page and every slide and inspect the output for clipping, overlaps, tiny text, missing glyphs, broken citations, wrong plot labels and invalid source links. Verify the PDF's page count and the PPTX's 12-slide count. Open generated files through a parser/renderer, not just check that a file exists. Inspect bibliography warnings and unresolved references in the TeX build log.

The final submission ZIP should include PDF, PPTX, editable report/deck source, README, repository URL and an inventory/checksum file; reproducibility artifacts can be included directly or linked by a precise manifest when large. The GitHub repository should keep raw licensed video data out of ordinary commits and provide pinned download instructions instead. A quick-demo receipt should show the command and actual real-data output.
