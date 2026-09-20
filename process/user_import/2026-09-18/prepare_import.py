"""User-authorized, hash-checked local library import; no network or PDF extraction."""
from pathlib import Path
import csv, json, hashlib, shutil, re
from collections import Counter

ROOT=Path(__file__).resolve().parents[4]
PROJECT=ROOT/'TIV_Continual_Driving_World_Models_survey'
RUN=Path(__file__).resolve().parent
LIB=ROOT/'library'
DATE='2026-09-18'

def csvread(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def csvwrite(p,rows,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)
def save(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def backup(p):
    if p.exists():
        q=RUN/'backups'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True)
        if not q.exists():shutil.copy2(p,q)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

old=csvread(PROJECT/'process/literature_repair/2026-09-18/manifest.csv')
expanded=csvread(PROJECT/'process/topic_literature_expansion/2026-09-18/candidates.csv')
lookup={x['id']:x for x in old+expanded}
names={
 'C84':'2022_C84_Continual_learning_based_trajectory_prediction_with_memory_augmented_networks.pdf',
 'D07':'2025_D07_Progressive_Robustness_Aware_World_Models_in_Autonomous_Driving_TechRxiv_v1.pdf',
 'S02':'2023_S02_Rethinking_Trajectory_Prediction_Online_Task_Free_Continual_Learning.pdf',
 'S03':'2026_S03_DESN_Continual_Interactive_Behavior_Learning_Network_SSRN_6178780.pdf',
 'S09':'2026_S09_C2INet_Continual_Causal_Intervention_PR_113829.pdf',
 'X11':'2026_X11_Trajectory_prediction_continual_learning_dynamic_feature_weights.pdf',
 'X15':'2024_X15_Loss_of_plasticity_in_deep_continual_learning_Nature.pdf',
 'U01':'2026_U01_Xu_From_Foresight_to_Reactive_Traffic_Worlds_SSRN_7383662.pdf'}
lookup['U01']=dict(id='U01',title='From Foresight to Reactive Traffic Worlds: A Survey of Driving World Models for Closed-Loop Simulation',doi='10.2139/ssrn.7383662',authors='An Xu|Zekai Jin|Hanrong Zhang|Xiaoning Sun|Chengbo Zhang|Yunfei Yin',year='2026',venue='SSRN preprint; local six-author version',source_url='https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7383662')
lookup['S09']['venue']='Pattern Recognition 179 (2026):113829'
lookup['X11']['venue']='Computer-Aided Civil and Infrastructure Engineering 49 (2026):100057'
lookup['X15']['authors']='Shibhansh Dohare|J. Fernando Hernandez-Garcia|Qingfeng Lan|Parash Rahman|A. Rupam Mahmood|Richard S. Sutton'
categories={'C84':'C','D07':'D','S02':'A','S03':'A','S09':'C','X11':'A','X15':'C','U01':'D'}
roles={'C84':'跨领域持续预测：外部记忆与稀疏回放','D07':'驾驶世界模型近邻综述：鲁棒性与适应','S02':'驾驶直接证据：task-free 协议与失败诊断','S03':'驾驶直接组件证据：冻结骨干与扩展拼接','S09':'跨领域持续预测：先验记忆与去混杂；含补充车辆数据分析','X11':'驾驶直接组件证据：复杂度加权与保持；协议限制','X15':'跨领域诊断：可塑性损失与遗忘的区别','U01':'用户前作：模拟器反馈能力与证据边界'}
si={'U01':'included: PDF pp.19–24; Tables S1/S2 and search protocol',
 'X15':'included: Methods pp.8–16; Extended Data pp.17–26; separate reporting/peer-review assets not in this PDF',
 'S09':'referenced_not_obtained: supplementary Appendices A–C, DOI landing/CDN inaccessible',
 'C84':'not_identified_in_supplied_pdf','D07':'not_identified_in_supplied_pdf','S02':'not_identified_in_supplied_pdf','S03':'not_identified_in_supplied_pdf','X11':'not_identified_in_supplied_pdf'}

notes={
'C84':[
('研究对象与更新','行人轨迹预测 CLTP-MAN：预训练 GRU 编码器与记忆控制器，外部 key–value 记忆、多跳注意力、预测模块更新及稀疏经验回放。旧任务各保留 1% 样本在 Coreset，每任务回放 3 次、每次抽 80 个样本。','PDF pp.3–7; Algorithm 1; §3–4.3'),
('持续协议与保持','ETH/UCY 重组为 ETH、STU、ZARA，测试 6 个顺序；SDD 取 4 个场景、24 个排列中抽 6 个。报告逐阶段旧任务误差矩阵的 AER 与 FGT，不是只报告末任务精度。','PDF pp.6–9; Eqs.17–18; Tables 1–2,7–8'),
('可提取数值','ETH→STU→ZARA、Nr=3、Ns=80 时 AER(ADE/FDE)=0.39/0.77，FGT=0.04/0.08（两种误差指标，沿用论文单位；勿与 SDD 像素误差混合）。5 次重复及阴影描述位于 Fig.6 的说明；不能扩展为所有表均有 5-seed 置信区间。','PDF p.7 Tables 3–4; p.8 §4.6.2'),
('适用边界','[Analysis] 这是历史轨迹条件的多模态预测组件，不是经自车动作干预检验的交通 world model。未提供驾驶闭环策略比较、独立评估器或碰撞安全保持；1% Coreset 不等于总记忆预算，外部记忆也应计入。','PDF pp.6–11'),
('写作用途','机制节：区分检索记忆与回放样本；协议节：保留矩阵与顺序敏感性。分类由 D 待核验调整为 C/T2 跨领域实证。','本项目分析')],
'D07':[
('论文身份','TechRxiv v1，封面 8 December 2025；PDF 21 页，正文印刷页 1 对应 PDF p.2。页眉 JOURNAL OF LATEX CLASS FILES / AUGUST 2021 是模板，不是发表年份或期刊。13 位作者与题录一致。','PDF pp.1–2'),
('组织框架','以鲁棒性组织驾驶 WM，划分 Robustness 1.0–3.0，覆盖范式、架构、下游任务与适应能力。可作为本综述需要正面对照的近邻。','PDF pp.2–6; Fig.1–4'),
('评价缺口','讨论开放环与闭环规划的落差，以及可信评价、可控干预；明确开放环难以评估模型预测动作引发的环境响应。','PDF pp.14–16; §VI'),
('适用边界','[Analysis] 综述中的 continual adaptation/outlook 是问题陈述，不能编码为作者已运行的持续更新、历史保持或独立闭环实证。','PDF pp.14–16'),
('写作用途','Related surveys 对照：已有鲁棒性路线；本项目增加持续更新单元、旧能力保持和资源约束下的再验证。','本项目分析')],
'S02':[
('持续定义','任务标签及切换对模型隐藏，样本按流到达。One-Shot 每批只观察一次；Few-Shot 每 20 批重复观察 5 次，是放宽在线约束。测试器可使用潜在任务标签，模型不可使用。','PDF p.3 §II-C; p.5 §IV-C'),
('协议与数据','INTERACTION：ZS0 匝道并线预训练，随后 MA 路口→FT 环岛→OF 环岛；1 s 历史预测 3 s，batch=16。UQnet 用轨迹及地图，比较 Static、Offline、One-Shot、Few-Shot。','PDF pp.4–5; Table I; Fig.2'),
('证据贡献','同时评价新任务未更新时泛化、每批更新后的适应、每批之后旧任务回测。Fig.2 展示直接在线微调仍有适应不足，Fig.3 展示旧知识遗忘；这是强协议依据和失败诊断，不是一个已经解决遗忘的新算法。','PDF pp.4–6; §III; Figs.2–3'),
('适用边界','[Analysis] FDE/MR 是开环车辆预测指标，未构成动作条件世界模型、反应式闭环控制或安全保持实证。不能把 Offline 称为数学保证的上界：文中 Few-Shot 在 OF 可超过它。','PDF pp.5–6'),
('写作用途','优先纳入 A 类驾驶直接组件/协议证据；支持任务 ID 隐藏、更新预算一致、泛化/适应/保持分开统计。','本项目分析')],
'S03':[
('方法与输入','DESN 以 Social-STGCNN 为基本网络，通过冻结主网络、为后续任务增加 stitching layers 学习新的交互模式。该稿明确标注未同行评审。','PDF pp.1,3–5; Algorithm 1'),
('协议与保持','INTERACTION 五个车辆场景序列；约 10,000 片段按 7:2:1 分为训练/测试/验证；观察 2 s、预测 4 s。学习后回测所有已学场景；改变首场景测试顺序影响。','PDF pp.6–10; Tables 1,3–4'),
('关键结果','五场景结束后平均 ADE/FDE(m)：Vanilla 1.72/4.56、Joint-Training 1.29/3.25、DESN 1.36/3.36。只能说明该设置下差距，不能称严格零遗忘。','PDF p.10 Table 3'),
('资源代价','复杂度段落报告 ST5 策略骨干 79.59k 参数、每新增任务 6.59k、五任务总模型约 1.33 倍。主性能比较用 ST15，参数段落写 ST5；保留这一配置不一致，勿直接拼成 ST15 的开销。','PDF p.9 Experiment 3; p.10 final paragraph'),
('适用边界','[Analysis] 任务特定分支的选择/任务识别与扩展成本需单列，不能假设 task-free；没有策略闭环和独立安全结果。不能与 A12 DEITP 合并：题名、作者及 DOI 均不同。','PDF pp.3–5,9–10'),
('写作用途','A 类车辆持续预测组件，结构扩展机制与成本节；与有限预算回放形成机制对照，不直接当本项目必须复现的基线。','本项目分析')],
'S09':[
('版本与模块','期刊最终版 Pattern Recognition 179(2026):113829。C2INet 用环境混杂潜变量、可记忆先验、伪特征队列和变分目标；支持不同预测骨干。','PDF pp.1,3–5; Eqs.1–12'),
('持续实验','主基准 ETH-UCY、Synthetic、SDD；每任务 300 epochs，首任务 50-epoch warm-up；5 个随机种子、best-of-20 预测。论文 online 术语不能自动等同 S02 单遍在线。','PDF pp.5–6 §4.1–4.4'),
('保持证据','报告累计任务 ADE/FDE 与 BWT，Table 1 的冒号表示已见任务聚合，不是每一列单独任务的独立测试分数。BWT 表明确较低更好，与基于 accuracy 的标准 BWT 符号不能混用。','PDF pp.6–9; Tables 1–4; §4.6'),
('扩展数据与边界','另有 Apollo 车辆/混合参与者密度场景分析，因此不应概括为完全无车辆数据；核心方法证据以持续轨迹预测为主，仍无自车可执行动作→他车响应的匹配干预闭环证据。','PDF pp.10–11 §4.13–4.14'),
('需保留的原文疑点','Table 6 写 online Storage=34B、Parameters=3664，度量边界不足以重建总内存；正文 ADE 的 MSE 描述与惯用欧氏距离口径有差异。不得将 34B 当总模型/训练成本，不进行跨论文 ADE 合并。','PDF p.5 §4; p.10 Table 6'),
('补充材料缺口','正文多处指向独立 Appendix A/B/C，当前 13 页 PDF 未含这些附录。出版页 403，正文给出的 seanlxh/C2INet 仓库本轮 404；补充材料仍待取得，影响伪代码与额外结果的完整性。','PDF pp.5,12; 本轮网络核验日志'),
('写作用途','C 类可迁移机制，正文主要结果可引用；因果术语按作者建模假设表述，不写成真实交通干预因果已识别。','本项目分析')],
'X11':[
('方法','驾驶车辆预测，复杂度驱动特征权重、C-EWC、优先回放、渐进解冻和复杂度触发适应。论文区分训练/离线更新与前向推理。','PDF pp.6–8; p.13 §4.2.7'),
('保持结果','Table 7 在 Argoverse 1.1 上报告 FR：DWPN 基线 A=54.7%，全机制 F=33.7%；是相差 21.0 个百分点，不是 21% 相对下降。另有 EWC、复杂度 EWC、普通/优先回放消融。','PDF pp.11–12; Table 7'),
('数值与协议限制','高复杂度子集 minFDE=1.809 m、minADE=1.036 m、MR=0.253 来自 Table 8；不能与 Table 7 全机制 1.114/0.744 的分布直接比较。部分正文表号/数值不一致（p.11 RDW minADE 文本与表），本轮以明确表格为准并保留标记。','PDF pp.11–12; Tables 6–8'),
('成本','Full 前向 batch=1 延迟 10.8 ms、8.35M 参数；延迟只统计前向预测，不含持续更新及回放。','PDF p.13 Table 9'),
('适用边界','[Analysis] 可纳入 A 类组件证据但完整任务顺序、逐阶段历史矩阵和随机重复口径不足，不能给予与明确 task-free 流协议相同的证据强度。作者 p.1 明确 safety 指预测可靠性，不是碰撞避免保证。','PDF pp.1,8–14'),
('写作用途','复杂度/稀有交互样本选择与保持机制；资源账本必须把更新时延和前向时延分开。','本项目分析')],
'X15':[
('研究问题','研究学习新任务的能力是否随长期更新下降（plasticity loss），与旧任务记忆遗忘是不同诊断对象。实验包括持续 ImageNet、CIFAR-100 及蚂蚁强化学习。','PDF pp.1–6'),
('机制与证据','选择性随机重置低效用单元的 continual backpropagation；报告新任务表现、休眠单元、表示 stable rank、权重幅值。强化学习结果使用 continual backpropagation 加少量 L2，不得归为单独重置的纯效果。','PDF pp.5–6; Figs.3–4; Methods p.8'),
('范围','变化摩擦与固定摩擦长时程 PPO 均分析塑性下降；是一般深度持续学习证据，没有驾驶 world model 验证。','PDF pp.4–6; Methods pp.13–15'),
('附件','本地最终 PDF 26 页包括 Methods(pp.8–16)、Extended Data Figs.1–5(pp.17–21) 和 Tables 1–5(pp.22–26)。未将这些内部附录登记为独立论文或独立下载失败。','PDF pp.8–26'),
('写作用途','C 类诊断锚点：本项目三阶段 ABA 的保持/再适应不能推出长期可塑性结论。若以后加长序列，再增加新任务学习曲线；本轮不扩大必做实验。','本项目分析')]
}

def main():
    if (RUN/'migration_manifest.csv').exists(): raise SystemExit('Already imported; inspect existing manifest, do not rerun.')
    manifests=[]
    for k,name in names.items():
        b=json.loads((RUN/k/'source_bundle.json').read_text(encoding='utf8'))
        src=Path(b['source_path']).resolve(); dst=(LIB/'library/pdf'/name).resolve()
        assert src.is_relative_to((ROOT/'新增下载').resolve()) and dst.is_relative_to((LIB/'library/pdf').resolve())
        assert src.exists() and not dst.exists() and sha(src)==b['source_sha256']
        m=lookup[k].copy();m.update(original_path=str(src),destination_path=str(dst),sha256=sha(src),bytes=src.stat().st_size,pages=b['page_count'],category=categories[k],role=roles[k],si_status=si[k],version='preprint' if k in ['U01','D07','S03'] else 'publisher_final')
        manifests.append(m)
    # All source paths and hashes verified before the first move.
    for m in manifests:
        Path(m['original_path']).rename(m['destination_path'])
        assert sha(Path(m['destination_path']))==m['sha256']
    csvwrite(RUN/'migration_manifest.csv',manifests,['id','title','doi','authors','year','venue','original_path','destination_path','sha256','bytes','pages','category','role','si_status','version'])
    save(RUN/'migration_manifest.json',manifests)
    # Preserve original provenance and add current source location to prepared bundles.
    for m in manifests:
        k=m['id'];p=RUN/k/'source_bundle.json';b=json.loads(p.read_text(encoding='utf8'))
        b['original_source_path']=b['source_path'];b['source_path']=m['destination_path'];save(p,b)
        out=PROJECT/'evidence/_md'/f'{k}.md';backup(out)
        out.write_text(f"# {m['title']}\n\nSource: {m['destination_path']}\nSHA256: {m['sha256']}\n\n"+'\n\n'.join(f"## PDF p. {x['pdf_page']}\n\n{x['text']}" for x in b['pages']),encoding='utf8')
        if k in notes:
            p=PROJECT/'evidence'/f'{k}.md';backup(p)
            text=f"# {k} — {m['title']}\n\n核验日期：{DATE}；本地正文 {m['pages']} 页；版本：{m['version']}。\n\nDOI：[{m['doi']}](https://doi.org/{m['doi']})\n\n本地 PDF：[{Path(m['destination_path']).name}]({Path(m['destination_path']).as_posix()})\n\n分类：{m['category']}；用途：{m['role']}。全文解析并重点核对方法、协议及结果，未独立复现。\n\n"
            text+='\n\n'.join(f'## {h}\n\n{v}\n\n依据：{s}。' for h,v,s in notes[k])
            text+=f"\n\n## 补充材料状态\n\n{m['si_status']}。未识别到单独附件不等于确认没有附件。\n"
            p.write_text(text,encoding='utf8')
    # Database rows use the existing DOI key; only U01 is added.
    jp=LIB/'database/papers.jsonl';cp=LIB/'database/papers.csv';backup(jp);backup(cp)
    records=[json.loads(l) for l in jp.read_text(encoding='utf8').splitlines() if l.strip()]
    headers=list(csvread(cp)[0]); changes=[]
    for m in manifests:
        found=[x for x in records if (x.get('doi') or '').lower()==m['doi'].lower()]
        assert len(found)<=1
        if found: row=found[0];action='updated_existing'
        else:
            row={h:None for h in headers};row.update(paper_id='doi:'+m['doi'].lower(),first_seen=DATE,relevance_score=5);records.append(row);action='added'
        row.update(title=m['title'],authors=re.split(r'\s*[|;]\s*',m['authors']),year=int(m['year']),venue=m['venue'],doi=m['doi'],url=m['source_url'],local_pdf_path=Path(m['destination_path']).relative_to(LIB).as_posix(),pdf_available=True,download_status='downloaded',download_source='user_supplied_verified_pdf',last_checked=DATE,version_role=m['version'])
        extra=f"{DATE} user import {m['id']}; SHA256={m['sha256']}; {m['pages']} pages; evidence={PROJECT.name}/evidence/{m['id']}.md; {m['si_status']}."
        if m['id']=='U01':
            row.update(publication_date='2026-09-03',research_category='driving',relevance_reason=roles['U01'],evaluation_type='review',abstract=json.loads((RUN/'U01/source_bundle.json').read_text(encoding='utf8'))['pages'][0]['text'].split('Abstract—',1)[1].split('Index',1)[0].replace('\n',' '))
            extra+=' USER-AUTHORED. Local PDF has 6 authors including Hanrong Zhang; SSRN/Crossref list 5 omitting Hanrong Zhang. Local version authors retained; metadata conflict unresolved.'
        row['notes']=str(row.get('notes') or '')+'\n'+extra
        changes.append(dict(id=m['id'],paper_id=row['paper_id'],action=action))
    jp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf8')
    def flat(v):
        if isinstance(v,list):return '|'.join(str(a) for a in v)
        if isinstance(v,bool):return str(v).lower()
        return '' if v is None else v
    csvwrite(cp,[{h:flat(x.get(h)) for h in headers} for x in records],headers)
    csvwrite(RUN/'database_changes.csv',changes)
    # Core evidence ledger remains 134; supplements remain distinct screening stratum.
    ep=PROJECT/'evidence/evidence_ledger.csv';backup(ep);ledger=csvread(ep)
    by={m['id']:m for m in manifests}
    for row in ledger:
        k=row['id']
        if k=='C84':row.update(category='C',sublabel='C-跨领域持续预测',claim_tier='T2',grade='C',verification='全文已获取；方法/持续协议/结果已核对',new_context='✓',retention='✓',critical_event='—',decision='—',simulator='—',independent_eval='—',cost='△',headline='CLTP-MAN 在 ETH/UCY、SDD 序列任务中用外部 key-value 记忆与稀疏回放保持预测；有 AER/FGT 及历史回测，无驾驶闭环或安全保持验证。')
        if k=='D07':row.update(verification='全文已获取；框架/评价与展望已核对',headline='TechRxiv v1 鲁棒性驾驶世界模型综述，Robustness 1.0–3.0；讨论开放环/闭环与干预评价，属于近邻框架，不是持续学习实证。',new_context='—',critical_event='—',decision='—',simulator='—')
    csvwrite(ep,ledger)
    for p in (PROJECT/'evidence').glob('_worklist_*.json'):
        arr=json.loads(p.read_text(encoding='utf8'));changed=False
        for x in arr:
            if x.get('id') in ['C84','D07']:
                m=by[x['id']];x.update(pdf_abs=m['destination_path'],pages=m['pages'],category=m['category'],authors=m['authors'],text_chars=sum(len(z['text']) for z in json.loads((RUN/m['id']/'source_bundle.json').read_text(encoding='utf8'))['pages']));changed=True
        if changed:backup(p);save(p,arr)
    # Update current machine-readable download lists; preserve prior reports as historical.
    for rel in ['process/literature_repair/2026-09-18/manifest.csv','process/literature_repair/2026-09-18/supplement_candidates.csv','process/topic_literature_expansion/2026-09-18/candidates.csv']:
        p=PROJECT/rel;backup(p);arr=csvread(p)
        for x in arr:
            if x['id'] not in by:continue
            m=by[x['id']]
            for key in ['title','authors','venue','pages','sha256','bytes','version','si_status']:x[key]=m[key]
            x['local_pdf_path']=m['destination_path']
            if 'status' in x:x['status']='verified_pdf';x['candidate_category']=m['category'];x['notes']+=f" | {DATE} 用户提供全文，已核对；证据 evidence/{m['id']}.md。"
            if 'download_status' in x:x.update(download_status='downloaded_valid',verification_level='fulltext_protocol_and_results_checked',role=m['category']+'-component' if m['id']=='X11' else 'C-diagnostic')
        csvwrite(p,arr)
        q=p.with_suffix('.json')
        if q.exists():backup(q);save(q,arr)
    # Failed-main list now empty; retain still-open SI entries.
    fp=PROJECT/'process/literature_repair/2026-09-18/download_failures.csv';backup(fp)
    if fp.exists():
        fails=csvread(fp);fields=list(fails[0]) if fails else ['id','type','reason']
        remaining=[x for x in fails if x.get('id') not in by];csvwrite(fp,remaining,fields)
    # Link current report from previous dated reports so obsolete failures are not treated as current.
    for rel in ['process/literature_repair/2026-09-18/README.md','process/literature_repair/2026-09-18/DOWNLOAD_FAILURES.md','process/topic_literature_expansion/2026-09-18/README.md','process/topic_literature_expansion/2026-09-18/DOWNLOAD_STATUS.md']:
        p=PROJECT/rel;backup(p);text=p.read_text(encoding='utf8')
        p.write_text('> 后续更新（2026-09-18 用户导入）：本批涉及的 7 篇缺失正文已全部补齐。下文保留原下载过程；当前状态见 [用户导入报告](../../user_import/2026-09-18/README.md) 与 [当前缺口](../../user_import/2026-09-18/DOWNLOAD_FAILURES_CURRENT.md)。\n\n'+text,encoding='utf8')
    # Current project registry: 134 established core + 24 search additions + one author-owned review.
    registry=[];work={}
    for p in (PROJECT/'evidence').glob('_worklist_*.json'):
        for x in json.loads(p.read_text(encoding='utf8')):work[x['id']]=x
    for x in ledger:
        registry.append(dict(id=x['id'],title=x['title'],group='核心集',category=x['category'],year=x['year'],authors=x['authors'],venue=x['venue'],identifier=x['arxiv_doi'],inclusion_status='既有核心纳入',verification=x['verification'],local_pdf_path=work.get(x['id'],{}).get('pdf_abs',''),evidence_note=f"evidence/{x['id']}.md",role=x['headline'],si_status=by.get(x['id'],{}).get('si_status','未在本轮复核')))
    for arrpath in ['process/literature_repair/2026-09-18/supplement_candidates.csv','process/topic_literature_expansion/2026-09-18/candidates.csv']:
        for x in csvread(PROJECT/arrpath):
            k=x['id'];m=by.get(k)
            registry.append(dict(id=k,title=x['title'],group='检索增补',category=categories.get(k,x.get('candidate_category',x.get('role','?'))[:1]),year=x['year'],authors=x['authors'],venue=x['venue'],identifier=x.get('doi') or x.get('arxiv_id'),inclusion_status='全文编码完成，建议纳入' if m else '全文可用，待完整证据编码',verification='关键方法/协议/结果已核对' if m else x.get('verification_level','全文已获取，待精读'),local_pdf_path=x['local_pdf_path'],evidence_note=f'evidence/{k}.md' if m else '',role=roles.get(k,x.get('why',x.get('notes',''))),si_status=x['si_status']))
    m=by['U01'];registry.append(dict(id='U01',title=m['title'],group='用户前作',category='D',year='2026',authors=m['authors'],venue=m['venue'],identifier=m['doi'],inclusion_status='纳入近邻综述与评价框架引用',verification='全文及内附 SI 已核对；署名元数据有差异',local_pdf_path=m['destination_path'],evidence_note='evidence/U01.md',role=m['role'],si_status=m['si_status']))
    assert len(registry)==159 and len({x['id'] for x in registry})==159
    csvwrite(PROJECT/'Survey_paper/Selected_Papers_Survey_v3.csv',registry);save(RUN/'project_registry.json',registry)
    idx=PROJECT/'evidence/_INDEX.md';backup(idx)
    text=f"# 当前证据索引（{DATE} 用户全文导入后）\n\n核心集 134 个研究单元，C84/D07 已补齐；类别统计 {dict(Counter(x['category'] for x in ledger))}。\n\n当前总登记 159 条：134 核心 + 24 检索增补 + 用户前作 U01。159 不是已完成系统筛选的纳入数；补充项的证据状态逐行列明。\n\n[当前项目清单](../Survey_paper/Selected_Papers_Survey_v3.csv) · [本轮报告](../process/user_import/2026-09-18/README.md) · [引用整合](../process/user_import/2026-09-18/SELF_CITATION_INTEGRATION.md)\n\n"
    for cat in 'ABCD':
        text+=f'## {cat} 类核心\n\n| ID | 题名 | 核验状态 |\n|---|---|---|\n'
        text+='\n'.join(f"| [{x['id']}]({x['id']}.md) | {x['title']} | {x['verification']} |" for x in ledger if x['category']==cat)+'\n\n'
    text+='## 本轮补充证据\n\n'+'\n'.join(f"- [{k}]({k}.md)：{roles[k]}" for k in ['S02','S03','S09','X11','X15','U01'])+'\n'
    idx.write_text(text,encoding='utf8')
    claims=[]
    for k,items in notes.items():
        for n,(h,v,s) in enumerate(items,1):claims.append(dict(claim_id=f'{k}-{n:02}',paper_id=k,topic=h,claim=v,locator=s,provenance='Analysis' if '[Analysis]' in v or s=='本项目分析' else 'Paper',use=roles[k]))
    csvwrite(RUN/'evidence_claims.csv',claims)
    # Bibliography follows PDF identity with explicit preprint status and local author conflict.
    bib=[]
    for m in manifests:
        k=m['id'];authors=re.split(r'\s*[|;]\s*',m['authors'])
        kind='misc' if m['version']=='preprint' else ('inproceedings' if k=='S02' else 'article')
        key='Xu2026ReactiveTrafficWorlds' if k=='U01' else k+'_'+m['year']
        bib.append('@'+kind+'{'+key+',\n  title = {'+m['title']+'},\n  author = {'+' and '.join(authors)+'},\n  year = {'+str(m['year'])+'},\n  doi = {'+m['doi']+'},\n  '+('booktitle' if k=='S02' else 'howpublished' if kind=='misc' else 'journal')+' = {'+m['venue']+'},\n  note = {'+('Local PDF has six authors; SSRN and Crossref metadata omit Hanrong Zhang. Preprint, not peer reviewed.' if k=='U01' else 'Preprint; not peer reviewed.' if kind=='misc' else 'Verified against supplied full text on 2026-09-18.')+'}\n}')
    (RUN/'imported_references.bib').write_text('\n\n'.join(bib)+'\n',encoding='utf8')
    save(RUN/'import_summary.json',dict(imported=8,updated_existing=7,added=1,library_rows=len(records),core_count=len(ledger),registry_count=len(registry),categories=dict(Counter(x['category'] for x in ledger))))
    print(json.dumps(dict(library_rows=len(records),moved=len(manifests),project_rows=len(registry)),ensure_ascii=False))

if __name__=='__main__':main()
