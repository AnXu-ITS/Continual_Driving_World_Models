# -*- coding: utf-8 -*-
"""Build combined evidence_ledger.csv + _INDEX.md from all 134 per-paper .md records."""
import os, re, csv, json
from collections import Counter, OrderedDict

EVID = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\evidence"

SYM2WORD = {"✓": "supported", "△": "tradeoff", "—": "not_reported", "?": "insufficient"}
WORD2SYM = {"supported": "✓", "tradeoff": "△", "not_reported": "—", "insufficient": "?"}

CAPS = OrderedDict([
    ("new_context", ["新域适应"]),
    ("retention", ["旧域保持"]),
    ("critical_event", ["关键事件", "关键/罕见事件", "罕见事件"]),
    ("decision", ["规划决策"]),
    ("simulator", ["模拟器有效性", "模拟器"]),
    ("independent_eval", ["独立评价"]),
    ("cost", ["成本报告", "成本"]),
])

def flag_from_block(block, labels):
    for ln in block.splitlines():
        for lab in labels:
            if lab in ln:
                idx = ln.find(lab)
                rest = ln[idx+len(lab): idx+len(lab)+40]
                for w in ("supported", "tradeoff", "not_reported", "insufficient"):
                    if w in rest:
                        return w
                m = re.search(r"[✓△—?]", rest)
                if m:
                    return SYM2WORD[m.group(0)]
                # fallback whole line word
                for w in ("supported", "tradeoff", "not_reported", "insufficient"):
                    if w in ln:
                        return w
                return "insufficient"
    return "insufficient"

def grab_s1(txt, keys):
    for ln in txt.splitlines():
        if not any(k in ln for k in keys):
            continue
        s = ln.lstrip("- ").strip().replace("**", "")
        for sep in ("：", ":"):
            if sep in s:
                return s.split(sep, 1)[1].strip()
        s2 = re.sub(r"^[^/]*\/\s*", "", s)
        return s2.strip()
    return ""

rows = []
order = []
for id in sorted(os.listdir(EVID)):
    if not id.endswith(".md") or id.startswith("_"):
        continue
    order.append(id[:-3])
order = sorted(order, key=lambda x: (x[0], int(x[1:])))

for id in order:
    txt = open(os.path.join(EVID, id + ".md"), encoding="utf-8").read()
    lines = txt.splitlines()
    title = ""
    m = re.match(r"#\s+\S+\s*·\s*(.+)", lines[0]) if lines else None
    if m: title = m.group(1).strip()
    # blockquote line
    bl = ""
    for ln in lines:
        if ln.startswith("> **类别**"):
            bl = ln
            break
    cat = ""; sub = ""; tier = ""; grade = ""; ver = ""; head = ""
    m = re.search(r"\*\*类别\*\*\s*([ABCD])", bl); cat = m.group(1) if m else ""
    m = re.search(r"子标签\s*([^·]*?)\s*·\s*\*\*主张边界\*\*", bl); sub = m.group(1).strip().strip("`") if m else ""
    m = re.search(r"\*\*主张边界\*\*[：:]?\s*(T[123])", bl); tier = m.group(1) if m else ""
    m = re.search(r"\*\*综合等级\*\*[：:]?\s*([SABCD])", bl); grade = m.group(1) if m else ""
    m = re.search(r"\*\*核验状态\*\*[：:]?\s*([^\n]+?)(?:\s*·\s*|$)", bl); ver = m.group(1).strip() if m else ""
    m = re.search(r"> \*\*一句话\*\*[：:]\s*(.+)", txt); head = m.group(1).strip() if m else ""
    # section 4
    s4 = ""
    mm = re.search(r"## 4 分级(.*?)(?:\n## 5|\Z)", txt, re.S)
    if mm: s4 = mm.group(1)
    flags = {k: flag_from_block(s4, labs) for k, labs in CAPS.items()}
    # metadata
    authors = grab_s1(txt, ["作者", "Authors"])
    year = grab_s1(txt, ["年份", "Year"])
    venue = grab_s1(txt, ["发表 venue", "发表venue", "Venue"])
    arx = grab_s1(txt, ["arXiv / DOI", "arXiv或DOI", "arXiv /"])
    rows.append(dict(
        id=id, title=title, category=cat, sublabel=sub, claim_tier=tier, grade=grade,
        verification=ver, new_context=WORD2SYM[flags["new_context"]], retention=WORD2SYM[flags["retention"]],
        critical_event=WORD2SYM[flags["critical_event"]], decision=WORD2SYM[flags["decision"]],
        simulator=WORD2SYM[flags["simulator"]], independent_eval=WORD2SYM[flags["independent_eval"]],
        cost=WORD2SYM[flags["cost"]], authors=authors, year=year, venue=venue, arxiv_doi=arx,
        headline=head,
    ))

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

# INDEX
g = Counter(r["grade"] for r in rows); c = Counter(r["category"] for r in rows); t = Counter(r["claim_tier"] for r in rows)
ver = Counter(r["verification"] for r in rows)

L = []
L.append("# Evidence 汇总索引（全文库，134 个研究单元）\n")
L.append("> 依据 `Selected_Papers_Survey_v2`（去重 2 对同研究后）逐篇精读、证据提取与分级。综合等级与主体类别为两套独立标签。每能力格：✓已测且支持 / △已测但不支持·权衡 / —未报告 / ?信息不足。主张边界：T1已在驾驶中验证 / T2跨领域可迁移 / T3设计可能性。\n")
L.append("> 综合等级规则：S=主体A类且新域适应✓且旧域保持✓；A=主体A类但保持未测/受限；B=驾驶技术底座；C=跨领域可迁移机制；D=背景/近邻/边界对照。\n")
L.append(f"- 账本：`evidence_ledger.csv`（134 行）；逐篇：`evidence/{{id}}.md`；规范：`_SCHEMA.md`；文本缓存：`_text/`\n")
L.append("## 总览\n")
L.append(f"- 综合等级：{dict(sorted(g.items()))}")
L.append(f"- 主体类别：{dict(sorted(c.items()))}")
L.append(f"- 主张边界：{dict(sorted(t.items()))}")
L.append(f"- 核验状态：{dict(sorted(ver.items()))}\n")

def table(head_rows):
    L.append("| ID | 子标签 | 主张 | 等级 | 新域 | 保持 | 关键 | 决策 | 模拟器 | 独立 | 成本 | 核验 | 一句话 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in head_rows:
        h = (r["headline"] or "")[:58]
        L.append(f"| {r['id']} | {r['sublabel'][:20]} | {r['claim_tier']} | **{r['grade']}** | {r['new_context']} | {r['retention']} | {r['critical_event']} | {r['decision']} | {r['simulator']} | {r['independent_eval']} | {r['cost']} | {r['verification'][:8]} | {h} |")

for cls, label in [("A","A 类（直接驾驶证据）"),("B","B 类（驾驶技术底座）"),("C","C 类（跨领域可迁移机制）"),("D","D 类（背景/近邻）")]:
    L.append(f"\n## {label}\n")
    sub = [r for r in rows if r["category"] == cls]
    table(sub)

# key findings
L.append("\n## 关键发现（供正文综合）\n")
L.append("- **直接驾驶证据最完整（S，3 篇，均为组件级）**：A07（LW-PR2 车辆动力学，新域+旧域保持+闭环+成本全测）、A10（CMP 运动预测）、A11（H2C 轨迹预测）。三者是『预测组件持续学习』的最强直接证据，但都不是完整视觉 WM——支撑『组件级持续学习已有较强证据』，同时暴露『完整驾驶 WM 跨阶段保持』仍缺直接实证这一缺口。")
L.append("- **模型-策略共同更新（A01/A04/A05/A06）**：AdaWM(A04) 提供失配归因+二选一更新（动力学模型 vs 策略）；SAGE(A05) WM 与策略共同更新但旧域保持未测；Domberg(A06) 残差触发联合微调、明确放弃旧域保持（缩比车）。A01 的 transition 为 unknown（非学习式 WM）。")
L.append("- **两处边界对照（D）**：A02（Stackelberg『driver model』=博弈交互模型，更新的是策略非 WM）与 D08（LiloDriver，记忆增强规划器终身适应但不重训预测 WM），共同划清『持续策略/规划器适应』与『持续训练预测世界模型』的界限。")
L.append("- **生成器遗忘（A09）**：驾驶视频生成器微调提升视觉质量却牺牲动态空间精度（SCA），跨域回放可缓解——支撑『不能只看平均 loss』与『视觉质量≠动力学正确』。B25(MAD) 的运动/外观 LoRA 解耦是对应缓解设计。")
L.append("- **C 类迁移五问汇总（84 篇）**：可迁移机制集中在四类——① 回放/记忆（C05/C17/C28/C37/C45/C46/C60/C64/C75/C83 等）；② 在线动力学/MPC（C02/C03/C16/C18/C39/C43/C58/C59/C68/C74/C79/C80 等）；③ 表示/元学习（C03/C04/C19/C29/C30/C31/C32/C44/C47/C49/C69 等）；④ 时间抽象/options（C57/C72/C73/C77/C82 等）。共性失效假设：低维状态、离散动作、任务边界已知、episode 重置、无安全约束——均在驾驶中失效。")
L.append("- **C 类中与驾驶接口最近的机制**：C79（FTL 在线世界模型+no-regret 增量更新+MPC）、C80（AdaJEPA 闭环 MPC 内测试时自适应）、C83（WM 记而 actor 忘的组件级遗忘定位）、C71（WM 更新的反事实效用协议）——前两者可接驾驶在线 MPC，后两者分别支撑『组件定位』与『更新时机』论点。")
L.append("- **D 类近邻综述（D01/D03/D04/D05/D07）均未系统讨论持续学习**，仅列 challenge/future work（如 D03 明列 catastrophic forgetting 为挑战）；D01 是最接近的 taxonomy 对照。这为本综述的『持续学习是贯穿主线而非末节』定位提供直接的新颖性论据。")
L.append("- **需补全文 3 篇**：A12（DEITP，SciOpen 落地页）、C78（Iso-Dream，NeurIPS 落地页）、C84（CLTP-MAN，ScienceDirect 验证页）——均按摘要级/全文不可得诚实降权，待获取正文后升级核验。\n")

L.append("## 状态\n- 覆盖 `Selected_Papers_Survey_v2` 全部 134 个去重研究单元（A12/B30/C84/D8）。\n")

open(os.path.join(EVID, "_INDEX.md"), "w", encoding="utf-8").write("\n".join(L))

print("rows:", len(rows), "| grades:", dict(sorted(g.items())), "| cats:", dict(sorted(c.items())), "| tiers:", dict(sorted(t.items())))
print("verification:", dict(sorted(ver.items())))
# report parse issues
bad = [r["id"] for r in rows if not r["category"] or not r["grade"] or not r["claim_tier"]]
print("parse-issue ids:", bad)
print("wrote", csv_path, "and _INDEX.md")
