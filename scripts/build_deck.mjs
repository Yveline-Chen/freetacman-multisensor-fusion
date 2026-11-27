// Run this source from a private directory with the supplied Artifact Tool runtime.
import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const root = process.env.FREETACMAN_ROOT || path.resolve(process.cwd());
const staging = path.join(root, ".presentation-build");
const output = path.join(root, "delivery");
const setupOnly = process.argv.includes("--setup-only");
const font = "Noto Sans CJK SC";
const ink = "#173344";
const green = "#177F71";
const muted = "#566D7B";
const pale = "#E7EFEE";
const white = "#FFFFFF";
const methods = ["v", "t", "s", "late", "concat", "embrace", "gated"];
const names = {v:"V-only",t:"T-only",s:"S-only",late:"Late Fusion",concat:"Concat",embrace:"EmbraceNet",gated:"质量感知门控",equal:"固定等权",gated_no_quality:"去掉质量统计",gated_no_dropout:"去掉模态丢弃",vt:"V+T 重新训练"};
const colors = {late:"#906FB2",concat:"#3D829C",embrace:"#D17E45",gated:green};
const readJson = async relative => JSON.parse(await fs.readFile(path.join(root, relative), "utf8"));
const audit = await readJson("manifests/audit.json");
const data = setupOnly ? null : await readJson("results/evaluation/aggregate.json");
const diagnostic = setupOnly ? null : await readJson("results/first_frame_diagnostic/aggregate.json");
const efficiency = setupOnly ? null : await readJson("results/efficiency.json");
const pct = value => value == null ? "N/A" : (value * 100).toFixed(2);
const metric = (method, condition="clean", key="macro_f1") => data.methods[method].conditions[condition][key];
const fmt = obj => obj.mean == null ? "N/A" : `${pct(obj.mean)} ± ${pct(obj.sample_std)}`;
const p = Presentation.create({slideSize:{width:1280,height:720}});
await fs.mkdir(staging,{recursive:true});
await fs.mkdir(output,{recursive:true});

function text(slide, name, value, x, y, w, h, size=24, options={}) {
  const shape=slide.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{style:"solid",fill:"none",width:0}});
  shape.text=value;
  shape.text.style={typeface:font,fontSize:`${size}pt`,color:options.color||ink,bold:options.bold||false,alignment:options.align||"left",verticalAlignment:"top",wrap:"square",autoFit:"none",insets:0,...options};
  return shape;
}
function slide(title, subtitle="", notes="") {
  const s=p.slides.add();
  s.background.fill=white;
  text(s,"title",title,64,40,1150,65,32,{bold:true});
  if(subtitle) text(s,"subtitle",subtitle,66,111,1148,45,17,{color:muted});
  text(s,"page-number",String(p.slides.items.length).padStart(2,"0"),1174,673,44,25,12,{color:muted,align:"right"});
  s.speakerNotes.text=notes;
  return s;
}
async function image(slide,file,x,y,w,h) {
  const bytes=await fs.readFile(path.join(root,file));
  slide.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:file.endsWith(".jpg")?"image/jpeg":"image/png",alt:path.basename(file),fit:"contain",position:{left:x,top:y,width:w,height:h}});
}
function table(slide, name, values, x,y,w,h,widths,size=19) {
  const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
  t.borders.assign({style:"solid",fill:"#D6E1E3",width:.6});
  t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{top:8,bottom:8,left:12,right:8}});
  for(let r=0;r<values.length;r++) for(let c=0;c<values[0].length;c++) {
    const cell=t.getCell(r,c);
    cell.fill=r===0?ink:(r%2===0?"#F2F6F6":white);
    cell.text.style={typeface:font,fontSize:`${size}pt`,color:r===0?white:ink,bold:r===0,alignment:c===0?"left":"center",verticalAlignment:"middle"};
  }
  return t;
}
function chart(slide,title,categories,series,x,y,w,h,{max=100,min=0,majorUnit=20,numberFormatCode="0",legend=true,type="line"}={}) {
  const ch=slide.charts.add(type,{position:{left:x,top:y,width:w,height:h},title,titleTextStyle:{typeface:font,fontSize:"18pt",bold:true,fill:ink},categories,series,hasLegend:legend,legend:{position:"bottom",textStyle:{typeface:font,fontSize:"12pt",fill:muted}},xAxis:{textStyle:{typeface:font,fontSize:"13pt",fill:muted},line:{style:"solid",fill:"#B8C9CE",width:1}},yAxis:{min,max,majorUnit,numberFormatCode,textStyle:{typeface:font,fontSize:"12pt",fill:muted},majorGridlines:{style:"solid",fill:"#DFE7E9",width:.6}},chartFill:white,plotAreaFill:white,chartLine:{style:"solid",fill:"none",width:0},plotAreaLine:{style:"solid",fill:"none",width:0},lineOptions:{smooth:false}});
  return ch;
}
function box(slide,name,label,x,y,w,h,fill=pale) {
  const b=slide.shapes.add({name,geometry:"rect",position:{left:x,top:y,width:w,height:h},fill,line:{style:"solid",fill:"#8EA7B0",width:1}});
  b.text=label;b.text.style={typeface:font,fontSize:"20pt",color:ink,alignment:"center",verticalAlignment:"middle",insets:8};return b;
}
function arrow(slide,a,b,from="right",to="left") {
  slide.shapes.connect(a,b,{kind:"elbow",fromSide:from,toSide:to,line:{style:"solid",fill:"#567583",width:2},tail:{type:"triangle",width:"med",length:"med"}});
}

// 1. Minimal cover.
{
  const s=p.slides.add();s.background.fill=ink;
  text(s,"cover-context","多传感器信息融合课程 · 任务三",72,64,1120,42,21,{color:"#B4D8CF"});
  text(s,"cover-title","面向模态缺失与观测退化的\n视觉、触觉与运动状态\n融合操作识别",72,165,1120,270,42,{bold:true,color:white});
  text(s,"cover-subtitle","基于 FreeTacMan 的八类操作实验",76,481,1100,56,25,{color:"#D0DFE4"});
  text(s,"cover-author","课程项目汇报\n2026 年 11 月",76,588,850,70,18,{color:"#D0DFE4"});
  s.speakerNotes.text="完整题目：面向模态缺失与观测退化的视觉—触觉—运动状态融合操作识别——基于 FreeTacMan 的实验研究。成员姓名、学号与实际贡献未提供，configs/submission_metadata.json保留待填字段，不虚构成员贡献。数据来源：https://huggingface.co/datasets/OpenDriveLab/FreeTacMan，固定 revision 030316fb41d6fa1e58cccb4bbe0f6fddbb932671。";
}
// 2. Research questions.
{
  const s=slide("研究问题","从一条完整示范识别操作类别", "任务是监督操作识别，不是机器人策略学习，也不据此推断操作成功率。研究问题来自预先冻结的 docs/protocol.md。");
  const lines=[["多模态互补","融合视觉、触觉和运动状态，能否超过单模态？"],["传感器退化","某一路缺失、噪声增强或图像遮挡时，性能如何变化？"],["动态权重","同样的数据与增强下，质量门控是否优于简单融合？"]];
  lines.forEach((row,i)=>{text(s,`question-${i}`,row[0],76,207+i*128,245,46,26,{bold:true,color:green});text(s,`explain-${i}`,row[1],345,207+i*128,850,88,24);});
  text(s,"scope","评价范围：这八类任务、这一固定划分与预定义退化条件",76,628,1100,34,17,{color:muted});
}
// 3. Eight tasks with real observations.
{
  const s=slide("FreeTacMan 八类子集","640 条完整示范，每类 80 条", "实际训练示范中的第8个采样位置。选择规则：冻结清单中每类第一条训练示范，未根据预测挑选。图像及精确样本见 artifacts/slide_assets/selection.json。固定标签顺序与划分见 manifests/splits.json，完整审计见 manifests/audit.json。");
  const tasks=["UsbPlug","PullDrawer","PourWater","Stir","WipeBoard","Hammer","Unzip","SqueezeToothpaste"];
  const cn=["USB 插接","拉抽屉","倒水","搅拌","擦板","锤击","拉拉链","挤牙膏"];
  for(let i=0;i<8;i++){
    const x=66+(i%4)*292,y=174+Math.floor(i/4)*230;
    await image(s,`artifacts/slide_assets/${tasks[i]}_camera0.png`,x+41,y,192,192);
    text(s,`task-${i}`,cn[i],x,y+193,274,34,20,{align:"center"});
  }
  text(s,"split","每类训练 56 条、验证 12 条、测试 12 条；整条示范只属于一个集合",70,647,1120,31,17,{color:muted});
}
// 4. Exact sensor contract and alignment.
{
  const s=slide("三模态输入与进度对齐","保留 16 个有顺序的采样位置", "相机身份通过各类真实图像核实。camera3 为普通 RGB，camera1/2 为光学触觉。两路触觉作为一个模态。轨迹与视频分别按归一化记录进度采样，保留原始时间；不宣称硬件时间同步。审计记录121条示范含459个重复CSV时间间隔，原样保留。状态标准化仅用训练集。来源：manifests/audit.json、src/freetacman_fusion/data.py。");
  table(s,"sensor-contract",[["模态","输入","每时刻表示"],["V 视觉","camera3 场景图像","512 维"],["T 触觉","camera1 + camera2","1024 维"],["S 运动状态","相对位置、旋转、夹爪变化","7 维"]],72,190,1136,265,[210,626,300],21);
  text(s,"progress","视频与轨迹的时长存在差异",76,490,1100,44,24,{bold:true,color:green});
  text(s,"progress-detail","公共索引表示记录进度，原始帧号和时间仍保留。\n归一化仅使用训练集，编号、文件名和时间戳不进入分类器。",76,548,1100,83,21);
}
// 5. Editable model diagram.
{
  const s=slide("轻量时序融合模型","冻结图像编码器，训练投影、融合模块与 GRU", "ResNet18：He et al., CVPR2016，TorchVision IMAGENET1K_V1。各模态线性投影+GELU+LayerNorm到128维，融合后输入128隐藏单元GRU。模型见 src/freetacman_fusion/models.py。输入128×128，所有方法共享同一缓存。");
  const source=[],projection=[];
  ["V：16 帧 RGB","T：16 对触觉图像","S：16 组相对状态"].forEach((label,i)=>source.push(box(s,`sensor-${i}`,label,70,190+i*142,240,80,["#E5EEF8","#F7F0DF","#E8EEE9"][i])));
  ["ResNet18\n512 维至 128 维","共享 ResNet18\n1024 维至 128 维","状态投影\n7 维至 128 维"].forEach((label,i)=>projection.push(box(s,`projection-${i}`,label,365,185+i*142,252,91)));
  const gate=box(s,"quality-gate","质量感知门控\n加权求和",710,325,200,100);
  const gru=box(s,"temporal-gru","GRU\n保留操作顺序",990,325,210,100);
  const output=box(s,"class-output","8 类操作概率",990,508,210,70);
  const quality=box(s,"observed-quality","观测质量与可用标记",680,540,265,76,"#F1F4F5");
  source.forEach((node,i)=>{arrow(s,node,projection[i]);arrow(s,projection[i],gate);});
  arrow(s,gate,gru);arrow(s,gru,output,"bottom","top");arrow(s,quality,gate,"top","bottom");
}
// 6. Gate and training mechanism.
{
  const s=slide("质量感知门控与模态丢弃","质量来自实际观测，可用标记约束权重", "门控共享小网络读取各模态投影与5维质量统计，softmax后对缺失模态置零并重新归一。公式与实现见 models.py。图像质量为亮度、对比度、log Laplacian能量、截断像素比例、平坦区域比例。训练中p=0.3恰好丢弃一路模态，且至少剩一路。噪声强度与遮挡比例绝不作为门控输入。");
  text(s,"fusion-equation","hₜ = αᵥ,ₜ zᵥ,ₜ + αₜ,ₜ zₜ,ₜ + αₛ,ₜ zₛ,ₜ",76,195,1130,70,30,{color:green,bold:true});
  text(s,"weight-rule","可用模态权重之和为 1；缺失模态的权重为 0",80,275,1110,45,22);
  table(s,"quality-features",[["观测信息","门控可读取的量"],["图像质量","亮度、对比度、清晰度、截断与平坦比例"],["状态质量","有效值比例、相邻变化幅度、近常值比例"],["传感器状态","当前模态是否可用"]],75,350,1130,230,[260,870],20);
  text(s,"training-mechanism","训练时以 0.3 概率随机移除一个完整模态；其他融合方法使用同样的增强",80,619,1110,52,18,{color:muted});
}
// 7. Baselines and frozen training rules.
{
  const s=slide("对比方法与统一协议","3 个固定训练种子，验证集选择最佳检查点", "训练种子42/43/44共享同一测试集，标准差为训练重复的样本标准差，不是置信区间。AdamW1e-3、weight_decay1e-2、batch32、最多50epochs、patience8。clean概率0.5，其余4个中等增强各0.125。官方EmbraceNet模块版本c61b63dadc6fc8d719bb77475f4734f62697144e，固定随机种子单次采样推理。公开基线适配到本识别任务，不声称重现论文原始数据集成绩。https://github.com/idearibosome/embracenet");
  table(s,"baselines",[["比较组","实现"],["单模态","V-only、T-only、S-only"],["简单融合","概率等权平均、特征拼接"],["公开基线","官方 EmbraceNet 融合模块"],["提出方法","质量感知门控 + 模态丢弃"],["消融","固定等权、去质量、去丢弃、V+T 重训"]],75,185,1130,350,[280,850],21);
  text(s,"hyperparameters","AdamW 0.001     Batch 32     最多 50 轮     早停耐心 8 轮",80,578,1115,45,20,{color:green,bold:true});
  text(s,"fairness","同一划分、编码器、增强样本与评价条件；Concat 同样获得质量统计",80,630,1115,36,17,{color:muted});
}

if(!setupOnly){
  // 8. Main table and static-appearance diagnostic.
  {
    const s=slide("正常条件识别结果","Macro-F1 与 Accuracy，三次训练的均值 ± 样本标准差", "所有数字直接读取 results/evaluation/aggregate.json。held-out测试集96条，每类12条。首帧诊断独立训练同样V投影和GRU，只读首个观测，数据见 results/first_frame_diagnostic/aggregate.json。高正常条件得分受任务特定物体与背景影响，不能当作跨场景泛化证据。");
    table(s,"main-results",[["方法","Macro-F1 (%)","Accuracy (%)"],...methods.map(m=>[names[m],fmt(metric(m)),fmt(metric(m,"clean","accuracy"))])],70,185,805,425,[270,270,265],19);
    const d=diagnostic.methods.v_first_frame.conditions.clean.macro_f1;
    text(s,"first-frame-title","首帧视觉诊断",920,213,290,44,24,{bold:true,color:green});
    text(s,"first-frame-score",`${pct(d.mean)}%`,920,278,290,86,44,{bold:true,color:green});
    text(s,"first-frame-context","只看第一帧的 Macro-F1\n\n任务外观可能提供强线索。结果应结合退化测试解释。",920,378,280,202,20);
    text(s,"main-scope","96 条固定测试示范；三次训练共用测试集，标准差不代表独立数据划分的不确定性",75,639,1125,35,16,{color:muted});
  }
  // 9. Missing modalities, editable exact matrix.
  {
    const s=slide("模态缺失结果","同一模型接收七种非空输入组合", "表中各值为三次训练Macro-F1均值(%)。LateFusion只平均剩余分支；门控对缺失输入权重置零。单模态唯一输入缺失时N/A，完整明细在报告及conditions.csv。平衡鲁棒性缺失族只含6种非完整组合，完整VTS不进入均值。");
    const combinations=["vts","vt","vs","ts","v","t","s"];
    const rows=[["方法",...combinations.map(s=>s.toUpperCase())],...["late","concat","embrace","gated"].map(m=>[names[m],...combinations.map(c=>pct(metric(m,`missing_${c}`).mean))])];
    table(s,"missing-results",rows,65,205,1150,328,[235,...Array(7).fill(915/7)],18);
    text(s,"missing-interpretation",`仅状态输入：门控 ${pct(metric("gated","missing_s").mean)}%，Late ${pct(metric("late","missing_s").mean)}%\n训练仅丢弃一路模态，没有直接覆盖单模态输入。`,73,574,1125,79,21,{color:green,bold:true});
  }
  // 10. Pixel corruption and alignment controls.
  {
    const s=slide("噪声、遮挡与时间错位","三次训练的平均 Macro-F1 (%)；纵轴从非零值开始", "完整噪声/遮挡包含V与T各3个强度，报告给出全部误差条。此页展示V退化与T相对时移。噪声和遮挡在128px图像像素上注入，然后重算ResNet与质量统计。时移统一12步窗口2..13，横轴为采样位置偏移，不是毫秒。common-window与T-only控制保存在完整结果中。数据：results/evaluation/aggregate.json。");
    const groups=[["视觉高斯噪声",["0","0.02","0.05","0.10"],["clean","v_noise_002","v_noise_005","v_noise_010"]],["视觉遮挡面积",["0%","10%","30%","50%"],["clean","v_occ_010","v_occ_030","v_occ_050"]],["触觉相对错位",["−2","−1","0","+1","+2"],["temporal_mismatch_m2","temporal_mismatch_m1","temporal_mismatch_zero","temporal_mismatch_p1","temporal_mismatch_p2"]]];
    // Six decimal places in percent preserve more precision than shown while
    // staying within Excel's numeric cell precision in the embedded workbooks.
    groups.forEach((g,i)=>chart(s,g[0],g[1],["late","concat","embrace","gated"].map(m=>({name:m==="gated"?"Gate":names[m],values:g[2].map(c=>Number((metric(m,c).mean*100).toFixed(6))),line:{style:"solid",fill:colors[m],width:2},marker:{symbol:"circle",size:5,fill:colors[m]}})),48+i*405,190,390,365,i===2?{min:98,max:100.5,majorUnit:.5,numberFormatCode:"0.0"}:{min:90,max:102,majorUnit:2}));
    text(s,"time-caveat","时移采用相同的 12 点评价窗口，并设置三模态共同移动与 T-only 窗口对照",71,587,1135,48,20,{color:green});
    text(s,"combo",`V 缺失 + T 噪声 0.05：门控 ${pct(metric("gated","combined_v_missing_t_noise005").mean)}%，Late ${pct(metric("late","combined_v_missing_t_noise005").mean)}%`,71,644,1135,32,18,{color:muted,bold:true});
  }
  // 11. Ablation and cost.
  {
    const s=slide("消融与效率","同样的训练预算与独立批量一推理计时", "消融均重新训练，3seeds。VT无法覆盖S-only，所以平衡鲁棒总分记N/A，不将部分条件平均冒充完整指标。效率取seed42同一CPU线程数2、batch1、16步，20次正式计时，3次预热。完整路径从已解码采样帧开始，包含编码与质量/分类，排除MP4解码与相对姿态构造。详见 results/efficiency.json；GPU未使用。典型案例、门控权重变化与全量表在报告和代码输出中。");
    const abl=["gated","equal","gated_no_quality","gated_no_dropout","vt"];
    table(s,"ablation-results",[["设置","正常 F1","平衡鲁棒 F1"],...abl.map(m=>[names[m],pct(metric(m).mean),pct(data.methods[m].balanced_robustness_macro_f1.mean)])],67,194,730,309,[280,215,235],18);
    const e=efficiency.measurements.gated;
    text(s,"cpu-title","质量门控 · CPU",858,205,350,42,24,{bold:true,color:green});
    text(s,"pipeline-time",`${e.full_from_sampled_frames.median_ms.toFixed(1)} ms`,858,278,350,75,38,{bold:true,color:green});
    text(s,"pipeline-scope","每条示范，包含图像编码\n从已解码的采样帧开始",860,357,345,79,20);
    text(s,"cached-time",`缓存分类 ${e.cached_tensor_classifier.median_ms.toFixed(2)} ms\n可训练参数 ${(e.trainable_parameters/1e6).toFixed(3)} M`,860,475,345,95,21);
    await image(s,"artifacts/figures/case_B_fault_v.png",72,532,110,110);
    text(s,"case-counterexample","事后案例：SqueezeToothpaste_92\n视觉遮挡 50% 后，门控误判 Stir，Concat 仍正确。\n权重变化合理，不保证分类正确。",204,535,590,103,16);
    text(s,"robust-definition","平衡鲁棒 F1 对缺失、噪声、遮挡三族等权；时移与组合退化单列",72,667,1070,25,13,{color:muted});
  }
  // 12. Conclusions tied only to the observed experiment.
  {
    const s=slide("结论与交付","结论限定于固定八类子集与当前评价协议", "结论由实际结果生成，不预设提出方法最好。仓库：https://github.com/Yveline-Chen/freetacman-multisensor-fusion。成员姓名、学号与实际贡献仍待本人补充，见configs/submission_metadata.json。研究局限：无可靠会话ID，物体背景可能与标签相关，进度对齐并非硬件同步，测试96条，CPU128px冻结通用编码器。完整报告含混淆矩阵、权重变化、典型案例、四类退化与组合条件、消融和效率。");
    const cleanBest=[...methods].sort((a,b)=>metric(b).mean-metric(a).mean)[0];
    const robustBest=["late","concat","embrace","gated"].sort((a,b)=>data.methods[b].balanced_robustness_macro_f1.mean-data.methods[a].balanced_robustness_macro_f1.mean)[0];
    text(s,"finding-clean","正常条件出现上限：V 与四种融合方法均达到 100%",73,197,1133,73,25,{bold:true});
    text(s,"finding-robust",`平衡鲁棒最佳：${names[robustBest]}，Macro-F1 ${pct(data.methods[robustBest].balanced_robustness_macro_f1.mean)}%`,73,293,1133,73,25,{bold:true,color:green});
    text(s,"claim-limit",`质量门控平衡鲁棒 F1 为 ${pct(data.methods.gated.balanced_robustness_macro_f1.mean)}%，仍低于 Late Fusion。\n首帧视觉已很强，跨会话与跨场景泛化需要独立验证。`,75,398,1115,98,22);
    text(s,"delivery","交付：IEEE 报告、12 页 PPT、代码与固定清单、权重、预测、图表和 Demo",75,542,1120,72,21);
    text(s,"repository","github.com/Yveline-Chen/freetacman-multisensor-fusion",75,632,1115,32,17,{color:muted});
  }
}

for(const [i,s] of p.slides.items.entries()){
  const blob=await p.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(staging,`slide-${String(i+1).padStart(2,"0")}.png`),new Uint8Array(await blob.arrayBuffer()));
  const layout=await s.export({format:"layout"});
  await fs.writeFile(path.join(staging,`slide-${String(i+1).padStart(2,"0")}.layout.json`),await layout.text());
}
const candidate=path.join(staging,setupOnly?"setup-draft.pptx":"candidate.pptx");
await(await PresentationFile.exportPptx(p)).save(candidate);
if(!setupOnly){
  const skill="/home/agent/.codex/skills/builtins/presentations";
  const {finalizePresentation}=await import(pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
  const finalPath=path.join(output,"FreeTacMan_Multisensor_Presentation.pptx");
  await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath,pythonExecutable:process.env.CODEX_PRIMARY_RUNTIME_PYTHON,integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--validate-heading-fit",...[4,6,7,8,9,11].flatMap(n=>["--require-native-table-slide",String(n)])],explicitTotalSlideCount:12,requiredNativeTableOwnerSlides:[4,6,7,8,9,11],requiredNativeChartOwnerSlides:[10],nativeChartTargetApplication:"portable",materializeLiteralChartWorkbooks:true,fontPolicy:{basis:"design",families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(staging,"presentation.validation.json")});
  console.log(finalPath);
} else console.log(candidate);
