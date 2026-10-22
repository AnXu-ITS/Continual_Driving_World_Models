# -*- coding: utf-8 -*-
"""Build _INDEX.md and evidence_ledger.csv for the 42 A+B records."""
import json, os, re, csv

EVID = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\evidence"
WL = json.load(open(os.path.join(EVID, "_worklist_ab.json"), encoding="utf-8"))

SYM = {"supported": "✓", "tradeoff": "△", "not_reported": "—", "insufficient": "?"}

# id -> dict(grade, claim_tier, category_final, sublabel, headline, flags dict, verification)
S = {
"A01": dict(grade="A", tier="T1", cat="A", sub="A-模型-策略共同更新", new="tradeoff", ret="not_reported", cri="tradeoff", dec="supported", sim="tradeoff", ind="not_reported", cost="not_reported", ver="全文已读", head="CARLA人车交互在线meta-RL安全自适应：belief+conjectural lookahead在线更新策略+符号安全约束SSC近零碰撞；transition明确unknown(非学习式WM)、SSC知识扩展未实验、无旧域保持测评"),
"A02": dict(grade="D", tier="T1", cat="D", sub="D-边界对照", new="supported", ret="tradeoff", cri="supported", dec="supported", sim="not_reported", ind="not_reported", cost="not_reported", ver="全文已读", head="Stackelberg博弈建模AV-BV交互的闭环持续策略提升；Driver Model为博弈交互模型而非预测世界模型，更新对象为策略——属持续策略提升而非持续WM学习"),
"A03": dict(grade="A", tier="T1", cat="A", sub="A-动力学组件", new="supported", ret="not_reported", cri="not_reported", dec="supported", sim="tradeoff", ind="not_reported", cost="not_reported", ver="全文已读", head="递归RL在POMDP下逐时步生成MPC动力学模型参数θt，CARLA中对参数扰动做上下文内单回合适应；RNN权重冻结、belief每回合重置、无跨回合保持/遗忘——单次适应而非持续学习"),
"A04": dict(grade="A", tier="T1", cat="A", sub="A-模型-策略共同更新", new="supported", ret="not_reported", cri="tradeoff", dec="supported", sim="supported", ind="supported", cost="tradeoff", ver="全文已读", head="AdaWM用失配识别+对齐驱动低秩微调，选择性更新动力学模型(LoRA/NoLa)或策略(凸组合子单元)，缓解CARLA预训练→新任务微调退化；单次适应、旧域保持未测、二选一更新"),
"A05": dict(grade="A", tier="T1", cat="A", sub="A-模型-策略共同更新", new="supported", ret="not_reported", cri="supported", dec="supported", sim="not_reported", ind="supported", cost="tradeoff", ver="全文已读", head="SAGE用ensemble动力学WM生成fear/curiosity信号触发专家接管并持续更新策略，WM与策略共同更新；路线迁移/Waymo对抗/CARLA遮挡/真实UGV验证新域+闭环，旧域保持未测、WM为低维组件"),
"A06": dict(grade="A", tier="T2", cat="A", sub="A-缩比车辆/机器人", new="supported", ret="tradeoff", cri="tradeoff", dec="supported", sim="tradeoff", ind="tradeoff", cost="tradeoff", ver="全文已读", head="DreamerV3在线持续RL：WM预测残差(OPR/RPR)自动检测OOD触发WM+策略联合微调；DMC/ANYmal/1:10 F1Tenth缩比车验证；明确放弃旧域保持、缩比车≠道路汽车"),
"A07": dict(grade="S", tier="T1", cat="A", sub="A-动力学组件/A-缩比车辆", new="supported", ret="supported", cri="not_reported", dec="supported", sim="insufficient", ind="supported", cost="supported", ver="全文已读", head="LW-PR2：NN车辆动力学在线适应(增量LWPR伪回放+约束梯度)抗灾难性遗忘；新域+旧域保持+闭环MPC+成本均有实测，Gazebo+1/5 AutoRally缩比车；组件级、非道路汽车"),
"A08": dict(grade="A", tier="T1", cat="A", sub="A-动力学组件（缩比车平台）", new="supported", ret="tradeoff", cri="not_reported", dec="supported", sim="not_reported", ind="not_reported", cost="insufficient", ver="全文已读", head="Continual-MAML学习型车辆动力学NN，1/10缩比车TRIKart上MPPI闭环在线适应；meta参数跨任务保留、fast参数重置；无显式遗忘指标、任务边界已知、仅缩比车"),
"A09": dict(grade="A", tier="T1", cat="A", sub="A-生成器适应", new="tradeoff", ret="tradeoff", cri="tradeoff", dec="not_reported", sim="tradeoff", ind="supported", cost="not_reported", ver="全文已读", head="驾驶视频生成器微调提升视觉质量却牺牲动态空间精度(SCA)的遗忘式权衡；Ego-Exo4D跨域回放可缓解；单次微调+组件级+open-loop"),
"A10": dict(grade="S", tier="T1", cat="A", sub="A-交互/轨迹预测组件", new="supported", ret="supported", cri="not_reported", dec="not_reported", sim="not_reported", ind="tradeoff", cost="supported", ver="全文已读", head="CMP框架(稀疏meta-representation预训练+相似度驱动最优记忆缓冲)在nuScenes连续运动预测更新，显式给出新域适应(ADE)与旧域保持(RA/BTI)实证；仅轨迹预测组件、无动作条件/闭环"),
"A11": dict(grade="S", tier="T1", cat="A", sub="A-交互/轨迹预测组件", new="supported", ret="supported", cri="not_reported", dec="not_reported", sim="not_reported", ind="supported", cost="insufficient", ver="全文已读", head="H2C海马回路启发task-free重放式持续学习用于终身轨迹预测；双记忆(分离/完成)缓冲+重放损失显著缓解遗忘(MR-BWT降22.71pp)；轨迹预测组件、无闭环/规划"),
"A12": dict(grade="A", tier="T1", cat="A", sub="A-交互/轨迹预测组件", new="insufficient", ret="tradeoff", cri="not_reported", dec="not_reported", sim="not_reported", ind="insufficient", cost="not_reported", ver="摘要级/全文不可得", head="DEITP动态模型扩展+熟悉度自编码器任务识别缓解交互轨迹预测case-level遗忘；零遗忘仅在已知任务ID成立；本地仅SciOpen落地页(摘要+元数据)，全文待获取"),
"B01": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器/B-评价基准", new="not_reported", ret="not_reported", cri="tradeoff", dec="supported", sim="supported", ind="tradeoff", cost="supported", ver="全文已读", head="CarDreamer开源世界模型驾驶RL平台/基准，解耦WM主干、统一Gym接口与评价指标；为持续更新提供结构锚点，本身非持续学习证据"),
"B02": dict(grade="B", tier="T2", cat="B", sub="B-占据/潜在/视频生成底座", new="tradeoff", ret="not_reported", cri="tradeoff", dec="tradeoff", sim="tradeoff", ind="supported", cost="supported", ver="全文已读", head="Vista基于SVD的高保真可控驾驶视频生成WM(统一多模态动作条件+冻结主干LoRA)；泛化≠持续适应，提供动作接口/评价维度锚点"),
"B03": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="not_reported", ret="tradeoff", cri="tradeoff", dec="supported", sim="tradeoff", ind="tradeoff", cost="insufficient", ver="全文已读", head="RAMBLE端到端世界模型+RL驾驶(非对称VAE→transformer动力学→SAC)，IL初始化+KL锚软更新从模仿过渡到探索；非持续学习"),
"B04": dict(grade="B", tier="T3", cat="B", sub="B-决策接口/B-潜在世界模型底座", new="not_reported", ret="not_reported", cri="supported", dec="supported", sim="not_reported", ind="supported", cost="not_reported", ver="全文已读", head="LatentDriver自回归潜在WM与多重概率规划器联合，Waymax闭环达expert-level；状态分布/动作分布为显式预测接口锚点，非持续学习"),
"B05": dict(grade="B", tier="T3", cat="B", sub="B-评价基准", new="tradeoff", ret="not_reported", cri="not_reported", dec="supported", sim="supported", ind="supported", cost="not_reported", ver="全文已读", head="Bench2Drive-R解耦反应式行为控制器+生成式渲染器构建真实数据反应式闭环E2E-AD基准；评价底座，无持续学习协议"),
"B06": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="tradeoff", ret="not_reported", cri="supported", dec="supported", sim="tradeoff", ind="supported", cost="not_reported", ver="全文已读", head="博弈论风险塑形RL(GTR2L)：多层级博弈WM预测交互+代价+双不确定性，自适应rollout horizon+不确定性barrier；非持续学习"),
"B07": dict(grade="B", tier="T1", cat="B", sub="B-策略训练模拟器", new="tradeoff", ret="not_reported", cri="tradeoff", dec="supported", sim="tradeoff", ind="supported", cost="not_reported", ver="全文已读", head="VLM-SAFE离线safe-RL：DreamerV3 WM作安全感知想象引擎(新增safety/cost predictor，Qwen-VL离线标注)；单次离线训练、无适应/保持"),
"B08": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="tradeoff", ret="not_reported", cri="supported", dec="supported", sim="supported", ind="tradeoff", cost="tradeoff", ver="全文已读", head="ReconDreamer-RL用3DGS+视频扩散先验+运动学模型搭可编辑闭环驾驶模拟器，IL→RL训练策略；非持续学习"),
"B09": dict(grade="B", tier="T2", cat="B", sub="B-层级/分解结构", new="tradeoff", ret="not_reported", cri="supported", dec="supported", sim="not_reported", ind="supported", cost="tradeoff", ver="全文已读", head="World Model Robustness via Surprise Recognition：推断时Bayesian surprise识别并剔除污染表示(多表示选择+拒绝采样)；鲁棒性/失配检测，无参数更新/长期保持"),
"B10": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="not_reported", ret="not_reported", cri="supported", dec="supported", sim="tradeoff", ind="tradeoff", cost="supported", ver="全文已读", head="Raw2Drive双流(特权+原始传感器)对齐世界模型RL，CARLA v2/Bench2Drive闭环SOTA；预测接口分解/动作接口/模态分解锚点，非持续学习"),
"B11": dict(grade="B", tier="T1", cat="B", sub="B-占据/潜在/视频生成底座", new="tradeoff", ret="not_reported", cri="supported", dec="tradeoff", sim="supported", ind="supported", cost="supported", ver="全文已读", head="ReSim可控视频扩散驾驶WM(CogVideoX+Video2Reward)，未来视频/ego轨迹/标量奖励三接口显式分解；离线课程训练、非持续学习"),
"B12": dict(grade="B", tier="T1", cat="B", sub="B-层级/分解结构", new="not_reported", ret="not_reported", cri="supported", dec="supported", sim="not_reported", ind="supported", cost="tradeoff", ver="全文已读", head="WorldRFT规划导向潜在WM：目标区域/空间路径/时序轨迹三预测接口分解+GRPO强化微调主动避碰；非持续学习"),
"B13": dict(grade="B", tier="T1", cat="B", sub="B-层级/分解结构", new="supported", ret="not_reported", cri="not_reported", dec="supported", sim="not_reported", ind="supported", cost="not_reported", ver="全文已读", head="DynaDreamer把可辨识底盘物理参数注入BEV-WM的prior/posterior，单模型零样本跨异构底盘适应；WM权重固定、物理参数在线重辨识——辨识≠持久学习"),
"B14": dict(grade="B", tier="T3", cat="B", sub="B-层级/分解结构", new="supported", ret="not_reported", cri="not_reported", dec="supported", sim="tradeoff", ind="supported", cost="not_reported", ver="全文已读", head="VDD将自车动力学与环境转移解耦(目标状态+PID接口+PAD/PAT)，提高对动力学参数变化鲁棒性；选择性更新对象设计底座，非持续学习"),
"B15": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="not_reported", ret="not_reported", cri="supported", dec="supported", sim="tradeoff", ind="supported", cost="supported", ver="全文已读", head="Think2Drive以DreamerV3/RSSM潜在WM作神经模拟器在CARLA-v2 39个corner case训练planning-only planner；非持续学习"),
"B16": dict(grade="B", tier="T3", cat="B", sub="B-占据/潜在/视频生成底座", new="not_reported", ret="not_reported", cri="not_reported", dec="tradeoff", sim="not_reported", ind="supported", cost="insufficient", ver="全文已读", head="OccWorld在3D语义占据空间构建预测-规划接口WM(自回归预测占据演化+自车轨迹)；非持续学习、离线规划非交互闭环"),
"B17": dict(grade="B", tier="T1", cat="B", sub="B-决策接口", new="not_reported", ret="not_reported", cri="supported", dec="supported", sim="tradeoff", ind="supported", cost="tradeoff", ver="全文已读", head="WoTE用BEV世界模型推理期预测轨迹候选未来BEV状态并打分选轨迹，NAVSIM/Bench2Drive SOTA；Online指运行时评价非在线训练"),
"B18": dict(grade="B", tier="T3", cat="B", sub="B-评价基准", new="not_reported", ret="not_reported", cri="tradeoff", dec="tradeoff", sim="tradeoff", ind="supported", cost="tradeoff", ver="全文已读", head="WorldLens驾驶WM全谱评价基准(生成/重建/动作跟随/下游/人类偏好五方面24维)；静态基准、标题Real World非实车长期部署"),
"B19": dict(grade="B", tier="T1", cat="B", sub="B-策略训练模拟器/B-决策接口", new="tradeoff", ret="not_reported", cri="not_reported", dec="tradeoff", sim="tradeoff", ind="supported", cost="tradeoff", ver="全文已读", head="不确定性感知MBRL：动作条件集成环境模型(视觉+物理+奖励)+不确定性自适应rollout截断；自适应截断≠长期保持"),
"B20": dict(grade="B", tier="T1", cat="B", sub="B-策略训练模拟器/潜在世界模型底座", new="supported", ret="not_reported", cri="tradeoff", dec="tradeoff", sim="not_reported", ind="not_reported", cost="tradeoff", ver="全文已读", head="InDRiVE奖励自由WM预训练(潜在集成分歧探索)，冻结参数zero-shot迁移+冻结WM的few-shot任务适配；非持续学习"),
"B21": dict(grade="B", tier="T3", cat="B", sub="B-占据/潜在/视频生成底座", new="not_reported", ret="not_reported", cri="tradeoff", dec="supported", sim="supported", ind="supported", cost="supported", ver="全文已读", head="MILE离线联合学习动作条件潜在动力学WM与模仿策略，3D→BeV归纳偏置+想象rollout跨城/跨天气闭环SOTA；非持续学习"),
"B22": dict(grade="B", tier="T2", cat="B", sub="B-视频生成底座", new="tradeoff", ret="not_reported", cri="supported", dec="tradeoff", sim="tradeoff", ind="tradeoff", cost="tradeoff", ver="全文已读", head="Drive-WM多视角驾驶WM(latent video diffusion+视角分解+统一条件接口+树搜索图像奖励)；可控生成≠真实交互因果或长期适应"),
"B23": dict(grade="B", tier="T3", cat="B", sub="B-占据/潜在/视频生成底座", new="not_reported", ret="not_reported", cri="not_reported", dec="not_reported", sim="not_reported", ind="not_reported", cost="insufficient", ver="全文已读", head="MUVO系统评估camera+lidar多模态生成WM传感器融合策略与3D occupancy几何表示；融合接口设计底座，非持续学习"),
"B24": dict(grade="B", tier="T3", cat="B", sub="B-策略训练模拟器", new="not_reported", ret="not_reported", cri="not_reported", dec="not_reported", sim="supported", ind="supported", cost="supported", ver="全文已读", head="TrafficBots数据驱动多智能体交通仿真WM(多智能体策略+时间不变人格+unicycle动力学)；可配置行为≠持续学习"),
"B25": dict(grade="B", tier="T3", cat="B", sub="B-层级/分解结构", new="supported", ret="not_reported", cri="not_reported", dec="tradeoff", sim="not_reported", ind="supported", cost="supported", ver="全文已读", head="MAD两条LoRA解耦适配通用视频基座(先骨架运动pose再渲染RGB)，<6%算力匹配/超越SOTA；单次域适配非长程防遗忘"),
"B26": dict(grade="B", tier="T3", cat="B", sub="B-层级/分解结构", new="not_reported", ret="not_reported", cri="not_reported", dec="tradeoff", sim="not_reported", ind="supported", cost="supported", ver="全文已读", head="Orbis 2两级层级驾驶WM(抽象长期DINO对齐语义潜在+细节短期VQ潜在)；层级结构/两阶段训练≠自主option发现或持续结构增长"),
"B27": dict(grade="B", tier="T3", cat="B", sub="B-层级/分解结构", new="not_reported", ret="not_reported", cri="tradeoff", dec="supported", sim="not_reported", ind="supported", cost="supported", ver="全文已读", head="Drive-HWM慢WM(VL-JEPA动态感知潜在)与快WM(Emu3逐帧预测)层级分解；输入变化≠参数持续学习"),
"B28": dict(grade="B", tier="T2", cat="B", sub="B-决策接口", new="tradeoff", ret="not_reported", cri="supported", dec="supported", sim="tradeoff", ind="supported", cost="tradeoff", ver="全文已读", head="RaWMPC用动作条件WM前向预测+显式风险代价做MPC选动作(零专家动作监督)；风险规划≠跨版本风险保持"),
"B29": dict(grade="B", tier="T3", cat="B", sub="B-层级/分解结构/B-评价基准", new="not_reported", ret="not_reported", cri="supported", dec="not_reported", sim="supported", ind="supported", cost="supported", ver="全文已读", head="用Pearl因果阶梯论证驾驶WM直接动作条件预测≠反事实预测，构建带匹配反事实真值的benchmark；短时域、替代自车动作不改变周车演化"),
"B30": dict(grade="B", tier="T2", cat="B", sub="B-评价基准", new="not_reported", ret="not_reported", cri="tradeoff", dec="not_reported", sim="supported", ind="supported", cost="supported", ver="全文已读", head="ACT-Bench开源驾驶WM动作保真评测基准(2286视频-轨迹对+ACT-ESTIMATOR+TERRA基线)；动作保真≠持续性或因果反应证明"),
}

FLAG_KEYS = [("new_context","新域适应"),("retention","旧域保持"),("critical_event","关键/罕见事件"),
             ("decision","规划决策/闭环"),("simulator","模拟器有效性"),("independent_eval","独立评价"),("cost","成本报告")]

# extract metadata from md files
def extract_md(id):
    p = os.path.join(EVID, id + ".md")
    txt = open(p, encoding="utf-8").read()
    meta = {}
    def grab(keys):
        # keys: label fragments; returns value after colon (full/half) or after "/ " fallback
        for ln in txt.splitlines():
            if not any(k in ln for k in keys):
                continue
            s = ln.lstrip("- ").strip()
            s = s.replace("**", "")
            # value after the first full/half colon
            for sep in ("：", ":"):
                if sep in s:
                    return s.split(sep, 1)[1].strip()
            # fallback: drop leading label + optional "/"
            s2 = re.sub(r"^[^/]*\/\s*", "", s)
            return s2.strip()
        return ""
    meta["authors"] = grab(["作者", "Authors"])
    meta["year"] = grab(["年份", "Year"])
    meta["venue"] = grab(["发表 venue", "发表venue", "发表 venue", "Venue"])
    meta["arxiv_doi"] = grab(["arXiv / DOI", "arXiv或DOI", "arXiv /"])
    return meta

# order: A then B (already in WL order)
order = [d["id"] for d in WL]

# build ledger
rows = []
for id in order:
    d = S[id]
    meta = extract_md(id)
    wl = next(x for x in WL if x["id"] == id)
    rows.append({
        "id": id, "title": wl["can_title"], "category": d["cat"], "sublabel": d["sub"],
        "claim_tier": d["tier"], "grade": d["grade"], "verification": d["ver"],
        "new_context": SYM[d["new"]], "retention": SYM[d["ret"]], "critical_event": SYM[d["cri"]],
        "decision": SYM[d["dec"]], "simulator": SYM[d["sim"]], "independent_eval": SYM[d["ind"]], "cost": SYM[d["cost"]],
        "authors": meta["authors"], "year": meta["year"], "venue": meta["venue"],
        "arxiv_doi": meta["arxiv_doi"], "headline": d["head"],
    })

# CSV
csv_path = os.path.join(EVID, "evidence_ledger.csv")
cols = ["id","title","category","sublabel","claim_tier","grade","verification",
        "new_context","retention","critical_event","decision","simulator","independent_eval","cost",
        "authors","year","venue","arxiv_doi","headline"]
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow(r)

# INDEX.md
lines = []
lines.append("# Evidence 汇总索引（A+B 批次，42 篇）\n")
lines.append("> 依据 `Selected_Papers_Survey_v2`，逐篇精读并提取证据、分级。综合等级与主体类别为两套独立标签；每能力格：✓已测且支持 / △已测但不支持·权衡 / —未报告 / ?信息不足。主张边界：T1已在驾驶中验证 / T2跨领域可迁移 / T3设计可能性。\n")
lines.append("> 综合等级规则（后处理统一）：S=主体A类 且 新域适应✓ 且 旧域保持✓；A=主体A类但保持未测/受限；B=驾驶底座；D=边界对照。据此 A07、A10、A11 由初审 A 升级为 S。\n")
lines.append(f"- 汇总账本：`evidence_ledger.csv`（可筛选）")
lines.append(f"- 每篇记录：`evidence/{{id}}.md`；规范：`_SCHEMA.md`；文本缓存：`_text/`\n")
lines.append("## 总览")
from collections import Counter
g = Counter(r["grade"] for r in rows); c = Counter(r["category"] for r in rows); t = Counter(r["claim_tier"] for r in rows)
lines.append(f"- 综合等级分布：{dict(g)}")
lines.append(f"- 主体类别分布：{dict(c)}")
lines.append(f"- 主张边界分布：{dict(t)}\n")

lines.append("## A 类（直接驾驶证据，12 篇）\n")
lines.append("| ID | 子标签 | 主张 | 等级 | 新域 | 旧域保持 | 关键 | 决策 | 模拟器 | 独立 | 成本 | 核验 | 一句话 |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["category"] == "A" or r["id"].startswith("A"):
        lines.append(f"| {r['id']} | {r['sublabel']} | {r['claim_tier']} | **{r['grade']}** | {r['new_context']} | {r['retention']} | {r['critical_event']} | {r['decision']} | {r['simulator']} | {r['independent_eval']} | {r['cost']} | {r['verification']} | {r['headline'][:60]} |")

lines.append("\n## B 类（驾驶技术底座，30 篇）\n")
lines.append("| ID | 子标签 | 主张 | 等级 | 新域 | 旧域保持 | 关键 | 决策 | 模拟器 | 独立 | 成本 | 核验 | 一句话 |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["category"] == "B":
        lines.append(f"| {r['id']} | {r['sublabel']} | {r['claim_tier']} | **{r['grade']}** | {r['new_context']} | {r['retention']} | {r['critical_event']} | {r['decision']} | {r['simulator']} | {r['independent_eval']} | {r['cost']} | {r['verification']} | {r['headline'][:60]} |")

lines.append("\n## D 类（边界对照）\n")
for r in rows:
    if r["category"] == "D":
        lines.append(f"- **{r['id']}** {r['title']} — {r['headline']}")

lines.append("\n## 关键发现（供正文综合）\n")
lines.append("- **直接驾驶证据最完整的三篇（S）**：A07（LW-PR2，动力学+缩比车，新域+旧域保持+闭环+成本全测）、A10（CMP运动预测，新域+旧域保持+成本）、A11（H2C轨迹预测，新域+旧域保持+独立评价）。三者均为『组件级』（动力学/轨迹预测），非完整视觉WM——支撑『预测组件持续学习』论点，但不等于完整WM持续学习已解决。")
lines.append("- **模型-策略共同更新（A01/A04/A05/A06）**：AdaWM(A04)提供失配归因+二选一更新；SAGE(A05)WM与策略共同更新但旧域保持未测；Domberg(A06)残差触发联合微调但明确放弃旧域保持(缩比车)。A01的transition为unknown(非学习式WM)，SSC知识扩展未实验。")
lines.append("- **A02 重分类为 D（边界对照）**：Stackelberg『driver model』是博弈交互模型，持续更新对象是策略，非预测世界模型——用于区分『持续策略提升』与『持续WM学习』。")
lines.append("- **生成器遗忘（A09）**：视觉质量↑/动态空间精度(SCA)↓的遗忘式权衡，跨域回放可缓解——支撑§7.2『不能只看平均loss』。")
lines.append("- **B类底座的结构锚点**：预测接口分解(OccWorld占据/WoTE未来BEV/WorldRFT三层轨迹/LatentDriver状态分布)、物理-模态分解(VDD自车-环境/MAD运动-外观/DynaDreamer ego dynamics)、动作接口(轨迹/waypoint/离散控制)、评价维度(WorldLens五方面/ACT-Bench动作保真/反事实benchmark)。这些是『持续更新应保持/更新哪些预测接口』的设计素材，本身均无持续学习验证。")
lines.append("- **需补全文**：A12(DEITP)本地仅落地页，需从 SciOpen 获取全文后再升级核验状态。\n")

lines.append("## 状态\n- 本批次覆盖 A 类 12 篇 + B 类 30 篇；C 类 84 篇 + D 类 8 篇待后续批次。\n")

open(os.path.join(EVID, "_INDEX.md"), "w", encoding="utf-8").write("\n".join(lines))
print("wrote", csv_path, "and", os.path.join(EVID, "_INDEX.md"))
print("grades:", dict(g), "categories:", dict(c), "tiers:", dict(t))
