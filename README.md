# FreeTacMan 多传感器融合操作识别

**面向模态缺失与观测退化的视觉—触觉—运动状态融合操作识别——基于 FreeTacMan 的实验研究**

本项目完成多传感器课程任务三：使用真实 FreeTacMan 示范，根据场景视觉 V、两路光学触觉组成的 T，以及相对运动状态 S，识别八类操作。代码包含单模态、简单融合、官方 EmbraceNet 模块、质量感知门控、消融、像素退化、缺失模态和时间错位实验。

GitHub：<https://github.com/Yveline-Chen/freetacman-multisensor-fusion>

## 已完成实验与主要发现

已完成 36 个检查点、七种主方法与四种消融的三种子对比、37 种评价条件和独立首帧诊断。1,221 组主评测与 3 组诊断结果均保留逐样本预测。独立复核对 117,504 条预测记录重算指标，和发布汇总的最大差异为 0。

下表均为 Macro-F1 百分比，`±` 为三个训练种子的样本标准差。

| 方法 | 正常条件 | 平衡鲁棒分数 |
|---|---:|---:|
| V-only | 100.000 ± 0.000 | N/A |
| T-only | 99.304 ± 0.602 | N/A |
| S-only | 97.913 ± 0.000 | N/A |
| Late Fusion | 100.000 ± 0.000 | **99.845 ± 0.033** |
| Concat | 100.000 ± 0.000 | 92.671 ± 1.071 |
| 官方 EmbraceNet | 100.000 ± 0.000 | 93.391 ± 2.057 |
| 质量感知门控 | 100.000 ± 0.000 | 94.257 ± 0.862 |

**简单的 Late Fusion 是本次完整覆盖鲁棒性比较中的最佳方法。** 门控比 Concat 高 1.586 个百分点，比 EmbraceNet 高 0.866 个百分点，但比 Late 低 5.588 个百分点，固定等权特征消融也略高于门控。三次重复不足以声称统计显著优势。

首帧视觉重新训练达到 **99.652 ± 0.602%**，说明这一划分的静态外观线索很强。正常条件接近满分不能证明模型学习了复杂时序接触推理。仅保留 S 时，门控为 **37.808%**，独立 S 与 Late 为 **97.913%**。训练按原规划只丢弃一路模态，没有直接覆盖单模态训练输入，而且门控三个种子都因干净验证集最早满分而选中第 1 轮检查点。这些是解释失败的协议限制，测试后没有据此调参重训。

在“视觉缺失 + 触觉噪声 0.05”条件下，门控只有 **54.289%**，Late 为 **98.957%**。案例也保留了门控失败而 Concat 正确的反例。门控会降低受遮挡模态的平均权重，但权重变化不等于可靠性校准或因果解释。

质量门控有 **307,401 个可训练参数**。CPU 2 线程、batch 1 的完整采样帧推理中位数为 **427.78 ms/示范**，已归一化缓存张量分类为 **0.743 ms/示范**。13 个特征缓存的提取时间合计约 1,610.56 秒。完整数字和计时边界分别在 `results/evaluation/aggregate.json`、`results/efficiency.json` 与 `results/validation/formal_output_audit.json`。

## 数据与任务

| 标签 | 官方任务目录 | 类别 | 训练 | 验证 | 测试 |
|---:|---|---|---:|---:|---:|
| 0 | UsbPlug | USB 插接 | 56 | 12 | 12 |
| 1 | PullDrawer | 拉抽屉 | 56 | 12 | 12 |
| 2 | PourWater | 倒水 | 56 | 12 | 12 |
| 3 | Stir | 搅拌 | 56 | 12 | 12 |
| 4 | WipeBoard | 擦板 | 56 | 12 | 12 |
| 5 | Hammer | 锤击 | 56 | 12 | 12 |
| 6 | Unzip | 拉开拉链 | 56 | 12 | 12 |
| 7 | SqueezeToothpaste | 挤牙膏 | 56 | 12 | 12 |
| **合计** | | **640 条示范** | **448** | **96** | **96** |

官方数据：<https://huggingface.co/datasets/OpenDriveLab/FreeTacMan>。固定版本为 `030316fb41d6fa1e58cccb4bbe0f6fddbb932671`。完整样本与每个源文件的字节数、SHA-256 在 `manifests/splits.json`。该划分文件的 SHA-256 为 `ddf3d50bc2567347ef4aace1ae26b6767dcbd66eb7a199d5ff2eeabcb8e87e3d`。此前开发时查看的 `UsbPlug_100` 至 `UsbPlug_109` 均进入训练集。

实际图像确认 `camera3` 为普通 RGB，`camera1/2` 为触觉。每条示范保留 16 个有序位置；状态包括相对初始位置 3 维、相对旋转向量 3 维、相对夹爪开口 1 维。模型只读取传感器数据、观测质量和可用标记。

原始文件约 4.94 GB，预处理缓存约 3.31 GB。下载逐文件校验 SHA-256。审计没有发现来源哈希跨集合冲突、完整样本内容重复或录制时间区间重叠。121 条示范有合计 459 个重复 CSV 时间间隔，预处理保留它们。CSV 与视频时长绝对差的中位数为 0.494 秒，最大为 3.556 秒。因此使用**归一化记录进度对齐**，不宣称硬件同步。官方没有可靠 session ID，示范级划分也不能证明跨会话、物体或背景泛化。

## 快速演示

运行环境实测为 Python 3.12、PyTorch 2.8.0 CPU、TorchVision 0.23.0。项目也支持可用的 CUDA 设备，但本次所有报告数字来自 CPU。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 无需下载原始数据或图像编码器：读取随包提供的真实测试示范特征。
python scripts/demo.py

# 同一个已训练模型在视觉缺失时的输出。
python scripts/demo.py --modalities ts
```

Demo 输出示范 ID、真实类别、预测类别、八类概率、平均融合权重和每个时刻的权重。`demo/clean.npz` 含每类一条预先按清单顺序选出的测试示范，选择不参考预测好坏。Demo 是缓存特征推理，不能用其耗时替代完整图像推理耗时。使用已经预处理的真实传感器帧可运行：

```bash
python scripts/demo.py --sample data/samples/UsbPlug_13.npz
```

该入口会按需下载 TorchVision 官方 ImageNet 权重，并实际编码图像。默认 checkpoint 为 `demo/gated_seed42.pt`；可用 `--checkpoint` 指定任意保存的模型。提供 `--output demo_prediction.json` 可保存预测。

## 完整复现

所有命令从仓库根目录运行。先保留提交的冻结清单，直接执行下载；不要重新随机划分。数据准备、缓存与已完成训练都支持身份校验后的复用。建议预留至少 12 GB 可用磁盘。

```bash
# 1. 下载指定 640 条示范、验证源文件哈希，生成224px的16点采样。
python scripts/prepare_data.py download --workers 8
python scripts/prepare_data.py prepare --workers 2
python scripts/prepare_data.py audit

# 2. 正常数据与所有像素扰动的冻结 ResNet18 特征。
python scripts/extract_features.py --threads 6

# 3. 七种主方法、四种消融，三个固定训练种子。
python scripts/train.py --methods all --seeds 42 43 44 --threads 2

# 4. 单独重新训练首帧视觉诊断模型。
python scripts/train.py --methods v_first_frame --seeds 42 43 44 --threads 2

# 5. 37种评价条件及首帧诊断。
python scripts/evaluate.py --methods all --seeds 42 43 44 --threads 2
python scripts/evaluate.py --methods v_first_frame --seeds 42 43 44 --conditions clean --output results/first_frame_diagnostic --threads 2

# 6. 独立的批量一完整推理计时与论文图表。
python scripts/benchmark_pipeline.py --threads 2
python scripts/plot_setup.py
python scripts/plot_results.py
python scripts/analyze_cases.py

# 7. 数据、掩码、时移索引、归一化和检查点等有针对性的检查。
python -m pytest -q
```

完整参数可用各脚本 `--help` 查看。随包提供的 `results/features_extraction.json` 记录图像尺寸、预训练权重 URL/哈希、像素扰动定义、各缓存哈希与实测提取时间；重新生成缓存后，该记录写入 `data/features/extraction.json`。运行配置、每轮日志、最佳验证预测及权重位于 `results/runs/<method>/seed_<seed>/`。完整测试预测保留在 `results/evaluation/<method>/seed_<seed>/`。

## 模型与公平性

| 方法键 | 含义 |
|---|---|
| `v`, `t`, `s` | 单独使用视觉、双触觉或相对状态 |
| `late` | 独立训练并选择的三个单模态模型，等概率平均 |
| `concat` | 投影特征、相同质量统计与可用标记拼接 |
| `embrace` | 未修改的官方 EmbraceNet 融合模块，逐时刻适配 |
| `gated` | 特征与观测质量生成动态权重，再输入 GRU |
| `equal` | 固定等权特征融合 |
| `gated_no_quality` | 可学习门控去掉显式质量统计 |
| `gated_no_dropout` | 质量门控去掉训练期模态丢弃 |
| `vt` | 仅用 V+T 重新训练质量门控 |
| `v_first_frame` | 独立训练的首帧视觉诊断 |

图像统一缩放至 128×128，使用同一个冻结 ResNet18；双触觉特征拼接为 1024 维。三模态分别投影至 128 维，GRU 隐藏维度 128。训练配置固定为 AdamW、学习率 0.001、weight decay 0.01、batch 32、最多 50 轮、验证 Macro-F1 连续 8 轮没有严格提升时停止。相同验证分数保留更早的检查点。

每次训练以 50% 概率使用正常输入，其他四个中等像素退化各占 12.5%。融合方法在相同 seed/epoch/demo 下获得相同增强，并以 0.3 概率移除恰好一个完整模态。归一化仅在正常训练数据上拟合。缺失模态不贡献特征、质量或权重。没有可用输入的模型记为 N/A；Late Fusion 仅对剩余分支平均。

门控的图像质量为亮度、对比度、对数 Laplacian 能量、截断比例、平坦比例；状态质量为有效比例、位置/旋转/夹爪相邻变化和近常值比例。扰动等级、类别、文件路径、示范编号、绝对时间和集合身份都不作为模型输入。

## 鲁棒性与效率解释

评价包括正常输入、7 个非空传感器组合、V/T 分别添加 0.02/0.05/0.10 高斯噪声、10%/30%/50% 持续遮挡、触觉相对偏移 −2 至 +2、共同移动窗口与 T-only 控制，以及两个预先定义的组合退化。噪声和遮挡在像素空间注入，再重新计算特征与质量统计。

时间错位始终用 12 个采样点，零偏移为原 16 点中的位置 2–13。触觉与对应质量/可用标记一起偏移，不使用循环平移或补零。横轴单位是采样位置，不能直接当成硬件毫秒误差。

主指标 Macro-F1 对八类等权。三次训练报告均值和样本标准差 `ddof=1`，共享同一个测试集。平衡鲁棒分数先对六种非完整模态组合、六种噪声、六种遮挡分别取平均，再对三族等权平均。正常条件、时间错位和组合退化不混入该总分。覆盖不完整的单模态或 VT 方法总分为 N/A。

`results/efficiency.json` 的完整推理从已解码的采样帧开始，包含图像处理、ResNet、质量、标准化、融合和分类，排除原始 MP4 解码、采样及相对姿态构造。它与已归一化特征张量的分类耗时分别报告。无 GPU 的项目不填造显存数字。

## 文件索引

| 路径 | 内容 |
|---|---|
| `docs/protocol.md` | 冻结实验协议和解释边界 |
| `manifests/` | 来源、清单、固定划分、下载和完整审计 |
| `src/freetacman_fusion/` | 数据、特征、模型、训练、评价和推理实现 |
| `scripts/` | 下载至图表、Demo 的可运行入口 |
| `results/runs/` | 配置、选定权重、逐轮日志、验证预测 |
| `results/evaluation/` | 每条件每种子预测、指标及汇总 |
| `results/first_frame_diagnostic/` | 独立首帧诊断 |
| `artifacts/figures/` | 由结果自动生成的论文图表与展示数据 |
| `docs/report.tex` | IEEE Conference 10pt 双栏报告源文件 |
| `docs/references.bib` | 数据、模型与实现来源 |
| `third_party/embracenet/` | 官方模块、MIT 许可及固定版本凭证 |
| `third_party/ieee_template/` | 官方 IEEEtran 类、参考文献样式和来源 |
| `demo/` | 小规模真实特征和已训练门控权重 |

原始 MP4/CSV 和大体积中间缓存通过固定下载清单复现，不放入 GitHub。报告、PPT、全部日志/预测/权重的提交包保存同一版本。若仓库中的证据使用分卷 ZIP，运行 `scripts/unpack_evidence.py` 恢复原目录，完整文件哈希由交付清单校验。

## 提交材料与完整性核验

- `delivery/FreeTacMan_Multisensor_Report.pdf`：IEEE Conference 10pt 双栏英文技术报告。
- `delivery/FreeTacMan_Multisensor_Presentation.pptx`：12 页中文展示，表格、结构图和曲线可编辑。
- `delivery/FreeTacMan_Multisensor_Presentation.pdf`：PPT 的固定版面预览。
- `dist/freetacman-fusion-submission.zip`：完整提交包，直接保留代码、报告、PPT、全部权重和逐样本结果的目录结构。
- `dist/freetacman-fusion-source.zip`：较小的源码快照；GitHub 根目录的证据分卷提供全部训练与测试证据。

PPT 使用 Noto Sans CJK SC 字体，保留原生文本、六张表格、结构图和三张内嵌数据图表。已检查文件结构、图表与工作簿数据一致性，并逐页查看最终文件的渲染；当前环境没有桌面 PowerPoint 或 Google Slides，未声称完成这两个应用中的打开测试。PDF 预览来自最终 PPTX 的 2 倍分辨率页面渲染，供固定版面展示。

从 GitHub 下载后，可用 Python 标准库完成证据恢复与校验，无需先安装 PyTorch：

```bash
python scripts/unpack_evidence.py
python scripts/verify_delivery.py --mode files
```

完整提交包已经包含展开的证据目录，无需运行分卷恢复。若本地保留原始 ZIP，可以运行以下命令，将 `--submission` 后的参数替换为原始 ZIP 的实际路径：

```bash
python scripts/verify_delivery.py --mode submission --submission /path/to/freetacman-fusion-submission.zip
```

报告源文件可用包含 XeLaTeX 和 BibTeX 的完整 TeX Live 重建；同时需要 Poppler 的 `pdfinfo` 和 `pdftotext`。构建程序会读取 `configs/submission_metadata.json` 更新作者区：

```bash
python scripts/build_report.py --output delivery/FreeTacMan_Multisensor_Report.pdf
```

作者姓名、学号、单位和各成员的实际贡献尚未提供，集中保留在 `configs/submission_metadata.json` 中；报告与 PPT 未虚构署名或分工完成情况。提交前应填写这些个人信息。仓库保持私有，尚未向课程平台提交。

## 引用与第三方来源

- FreeTacMan：<https://arxiv.org/abs/2506.01941>，官方项目 <https://opendrivelab.com/FreeTacMan/>。
- EmbraceNet：<https://doi.org/10.1016/j.inffus.2019.02.010>，官方实现 <https://github.com/idearibosome/embracenet>，固定 commit `c61b63dadc6fc8d719bb77475f4734f62697144e`。
- TorchVision ResNet18：<https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html>。
- IEEE 官方模板入口：<https://www.ieee.org/conferences/publishing/templates.html>，仓库内保留实际采用的 IEEEtran 1.8b 来源与许可。

详细来源、适配范围和许可在 `docs/third_party_sources.md`。本项目复现的是官方 EmbraceNet 融合模块在新数据任务上的适配，不声称复现原论文的原始数据集分数。
