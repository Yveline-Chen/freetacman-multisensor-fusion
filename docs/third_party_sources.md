# Primary sources and third-party provenance

Checked on **2026-11-27**. These are source references, not evidence that a local experiment has completed. Immutable data/code revisions and binary checksums belong in the generated manifests and third-party provenance records; a moving `main` or `master` link is not a sufficient reproducibility pin.

## FreeTacMan

- Paper: Longyan Wu, Checheng Yu, Jieji Ren, Li Chen, Yufei Jiang, Ran Huang, Guoying Gu, and Hongyang Li, **FreeTacMan: Robot-free Visuo-Tactile Data Collection System for Contact-rich Manipulation**. [arXiv:2506.01941](https://arxiv.org/abs/2506.01941), first posted 2025-06-02; the checked page lists version 4 revised 2026-03-09. DOI: [10.48550/arXiv.2506.01941](https://doi.org/10.48550/arXiv.2506.01941).
- Official code/project repository: [OpenDriveLab/FreeTacMan](https://github.com/OpenDriveLab/FreeTacMan).
- Official dataset: [Hugging Face OpenDriveLab/FreeTacMan](https://huggingface.co/datasets/OpenDriveLab/FreeTacMan).
- Dataset card: [README.md](https://huggingface.co/datasets/OpenDriveLab/FreeTacMan/blob/main/README.md). The card declares an MIT license and documents video/trajectory records, including TCP position/orientation and gripper distance fields. Retain the upstream license and confirm the actual selected files/schema in preprocessing.

Use the paper for the collection-system motivation and the dataset card/manifests for actual file organization. The paper's aggregate corpus scale is not the size of the selected eight-class experiment. The dataset card's publication/acceptance labels can change; the bibliography uses the verified arXiv record rather than guessing conference proceedings metadata.

**Local provenance:** the data pipeline pins revision `030316fb41d6fa1e58cccb4bbe0f6fddbb932671`. Download manifests, selected file hashes, camera mapping, class counts, rejected samples and split checksum are retained in `manifests/`. The split hash recorded by the camera mapping is `ddf3d50bc2567347ef4aace1ae26b6767dcbd66eb7a199d5ff2eeabcb8e87e3d`.

## EmbraceNet

- Paper: Jun-Ho Choi and Jong-Seok Lee, **EmbraceNet: A Robust Deep Learning Architecture for Multimodal Classification**, *Information Fusion*, vol. 51, pp. 259–270, 2019. DOI: [10.1016/j.inffus.2019.02.010](https://doi.org/10.1016/j.inffus.2019.02.010). [Author manuscript on arXiv](https://arxiv.org/abs/1904.09078).
- Author's official implementation: [idearibosome/embracenet](https://github.com/idearibosome/embracenet).
- Official PyTorch module: [`embracenet_pytorch/embracenet.py`](https://github.com/idearibosome/embracenet/blob/master/embracenet_pytorch/embracenet.py).
- Upstream license: [MIT license](https://github.com/idearibosome/embracenet/blob/master/LICENSE).

Preserve the original upstream module and license. Record the exact commit, upstream path and SHA-256 of the vendored file. Document any wrapper separately. The wrapper applies the official fusion module at each sampled time point and connects it to the same temporal recognition head used by other fusion methods. Availability and selection-probability inputs must follow the official interface. The module's stochastic feature sampling continues at evaluation, so the report must describe the actual fixed seed / fixed Monte Carlo policy.

The implementation receipt `third_party/embracenet/UPSTREAM.json` pins commit `c61b63dadc6fc8d719bb77475f4734f62697144e` and records no upstream modifications. The SHA-256 of `embracenet_pytorch/embracenet.py` is `8b3414181bd77cf37bb2f5b39d43bb2ce6cbd73bcf5afa8dbccb6b4e1d11df05`; the license SHA-256 is `63def471f62dc22e08dddc85b61c2c1e46a853542e81081951694d8feabe6ccc`.

The defensible replication statement is: **“We evaluate the official EmbraceNet fusion module within our shared FreeTacMan recognition pipeline.”** Do not claim to reproduce the original paper's benchmark scores or entire training pipeline. Our eight-class data, ResNet features, temporal head and augmentation protocol are project adaptations.

## Frozen image encoder, temporal model and optimization

- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, **Deep Residual Learning for Image Recognition**. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). Cite for the ResNet architecture. The actual implementation/weights identifier and checksum must additionally be recorded in the feature-extraction receipt.
- Kyunghyun Cho et al., **Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation**, EMNLP 2014, pp. 1724–1734. [ACL Anthology authoritative record](https://aclanthology.org/D14-1179/), DOI [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179). Cite for the gated recurrent unit.
- Ilya Loshchilov and Frank Hutter, **Decoupled Weight Decay Regularization**, ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). Cite for AdamW.

Architecture citations do not pin software. Save Python, PyTorch, TorchVision and image-decoding package versions, pretrained-weights identifier, preprocessing constants and relevant licenses in the runtime/provenance records.

## IEEE conference format

- Official entry: [IEEE Author Center — Authoring Tools and Templates](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/).
- Conference template page: [IEEE manuscript templates](https://www.ieee.org/conferences/publishing/templates.html).
- Official archive URL linked by the conference template page: [conference-latex-template.zip](https://www.ieee.org/content/dam/ieee-org/ieee/web/org/conferences/conference-latex-template.zip).
- Maintainer distribution when an IEEE-hosted archive is unavailable: [CTAN IEEEtran package](https://ctan.org/pkg/ieeetran); [package archive](https://mirrors.ctan.org/macros/latex/contrib/IEEEtran.zip).

Use `\documentclass[conference,10pt]{IEEEtran}` with the genuine class. Preserve its copyright/license notice, and do not reduce fonts or margins to manufacture the required page count. Remove sample-template guidance text and unused author blocks. Verify the rendered PDF has 8–9 pages, two columns, legible plots and references, and no unresolved citations or missing Chinese glyphs.

The environment has Noto Sans CJK SC and Noto Serif CJK SC fonts. At the initial environment check, `IEEEtran.cls`, `xeCJK.sty` and `ctex.sty` were not on TeX's search path. A local vendored IEEEtran class is an acceptable reproducible fallback. English report prose avoids a dependency on a full Chinese TeX setup; the Chinese author name can be rendered with an explicitly selected CJK font. Do not infer that the English-only LaTeX default can render Chinese correctly without inspecting the PDF.

An authentic IEEEtran 1.8b class was downloaded from the [ibiblio CTAN mirror](https://mirrors.ibiblio.org/CTAN/macros/latex/contrib/IEEEtran/IEEEtran.cls) and is stored at `third_party/ieee_template/IEEEtran.cls`. Its SHA-256 is `da751920a317ed318b7b5cd7fa585a6cc7d28502d457856382e9be24b10a3bd7`. IEEEtran is distributed under the LaTeX Project Public License 1.3; retain the package README and original notices. The IEEE-hosted ZIP endpoint did not return a usable archive in this environment; the CTAN distribution is the maintainer's documented alternative.

## Citation and licensing checklist

1. Cite the dataset paper and actual dataset source in the report's data section.
2. Cite EmbraceNet's paper and official code beside the baseline description.
3. Cite ResNet, GRU and AdamW where those design choices are introduced.
4. Keep third-party code, its license and immutable provenance together in the repository.
5. Do not change upstream copyright or authorship notices.
6. Do not apply this project's code license to downloaded raw dataset files without preserving their upstream terms.
7. Link source citations in the deck speaker notes and keep bibliography keys consistent with `references.bib`.
