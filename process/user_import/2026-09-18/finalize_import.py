from prepare_import import *

# Update supplementary material status after successful publisher retrieval.
status={
 'S09':'obtained: publisher SI 5 pages; Appendix A derivations pp.1–3, Algorithm 1 p.4, Fig.C.10 p.5',
 'X15':'included: Methods pp.8–16, Extended Data pp.17–26; obtained separate 40-page Peer Review File (not experimental SI)'}
for rel in ['process/literature_repair/2026-09-18/manifest.csv','process/literature_repair/2026-09-18/supplement_candidates.csv','process/topic_literature_expansion/2026-09-18/candidates.csv','Survey_paper/Selected_Papers_Survey_v3.csv','process/user_import/2026-09-18/migration_manifest.csv']:
    p=PROJECT/rel;arr=csvread(p)
    for x in arr:
        if x['id'] in status:x['si_status']=status[x['id']]
    csvwrite(p,arr)
    j=p.with_suffix('.json')
    if j.exists():save(j,arr)
registry=csvread(PROJECT/'Survey_paper/Selected_Papers_Survey_v3.csv');save(RUN/'project_registry.json',registry)

p=PROJECT/'evidence/S09.md';t=p.read_text(encoding='utf8')
start=t.index('## 补充材料缺口');end=t.index('## 写作用途',start)
t=t[:start]+'''## 补充材料已取得与新增证据

出版社 CDN 成功取得 5 页 Appendix，与正文的 C2INet 名称、Eq.11 队列剪枝及算法结构吻合。SI PDF pp.1–3 为 Appendix A 的推导，p.4 是 Algorithm 1，p.5 是 Figure C.10 的旧任务验证曲线。

**关键协议修正**：Algorithm 1 显式外循环按 K 个任务域运行，内循环每任务 L epochs；online/offline 的区别主要是先验样本/聚类与更新方式，不能仅凭 online 标签归入单遍、无任务边界 OTFCL。SI p.5 的验证曲线补足逐任务保持过程证据，但不提供驾驶闭环结果。推导以所给因果图与条件独立假设为前提，本轮未对每个等式作独立证明审计。

[补充 PDF](../../library/library/supplementary/S09_si_cdn.pdf)。CDN 成功与 API 返回非 PDF 的尝试记录均保留在本轮 `si_download_attempts.json`。

'''+t[end:]
t=t[:t.index('## 补充材料状态')]+f"## 补充材料状态\n\n{status['S09']}。\n";p.write_text(t,encoding='utf8')
p=PROJECT/'evidence/X15.md';t=p.read_text(encoding='utf8');t=t[:t.index('## 补充材料状态')]+f"## 补充材料状态\n\n{status['X15']}。\n\n[公开审稿文件](../../library/library/supplementary/X15_peer_review.pdf)已核对标题与 40 页页树。它是评审意见及作者回复，不是最终正文的独立实验 SI，也不另计论文。\n";p.write_text(t,encoding='utf8')

cp=RUN/'evidence_claims.csv';claims=csvread(cp)
claims=[x for x in claims if not (x['paper_id']=='S09' and x['topic']=='补充材料缺口')]
claims.extend([
 dict(claim_id='S09-SI-01',paper_id='S09',topic='online 实际协议',claim='算法按任务域外循环、每任务 L epochs；online 不能自动等同单遍 task-free。',locator='SI PDF p.4 Algorithm 1',provenance='Paper/Analysis',use='协议分类与对照公平性'),
 dict(claim_id='S09-SI-02',paper_id='S09',topic='保持曲线',claim='五任务 univ-eth-zara1-zara2-hotel 验证集 ADE 曲线提供训练过程证据；无驾驶闭环评价。',locator='SI PDF p.5 Figure C.10',provenance='Paper',use='持续预测保持'),
 dict(claim_id='U01-01',paper_id='U01',topic='评价单元',claim='按已评价配置区分反馈关系，策略循环单列。',locator='PDF pp.3–5; SI p.19',provenance='Paper',use='Scope / related surveys'),
 dict(claim_id='U01-02',paper_id='U01',topic='匹配干预',claim='同一前置条件下改变可行自车轨迹，相关他车动作分布应变化；非真实完整因果识别保证。',locator='PDF p.8 Eq.2',provenance='Paper',use='实验资格检查'),
 dict(claim_id='U01-03',paper_id='U01',topic='尺度边界',claim='单次交互有效性不能外推走廊/网络，需尺度匹配的证据。',locator='PDF pp.14–15; Table IV',provenance='Paper',use='Discussion / limitations'),
 dict(claim_id='U01-04',paper_id='U01',topic='本项目区别',claim='当前研究持续更新后的能力保持与再验证；前作没有提供该持续学习实验。',locator='U01 scope pp.1–3,19; current experiment design',provenance='Analysis',use='Contribution boundary')])
csvwrite(cp,claims)

# Attach SI to the existing parent records, never as extra papers.
jp=LIB/'database/papers.jsonl';records=[json.loads(l) for l in jp.read_text(encoding='utf8').splitlines() if l.strip()]
for x in records:
    key=next((k for k in status if (x.get('doi') or '').lower()==lookup[k]['doi'].lower()),None)
    if key:
        name='S09_si_cdn.pdf' if key=='S09' else 'X15_peer_review.pdf'
        x['notes']+=f'\n{DATE} later update: {status[key]}; library/supplementary/{name}. Earlier missing-SI note superseded.'
jp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf8')
cp=LIB/'database/papers.csv';headers=list(csvread(cp)[0])
def flat(v):
    if isinstance(v,list):return '|'.join(str(a) for a in v)
    if isinstance(v,bool):return str(v).lower()
    return '' if v is None else v
csvwrite(cp,[{h:flat(x.get(h)) for h in headers} for x in records],headers)

# Current outstanding materials, separate missing SI from unresolved edition comparison.
gaps=[
 dict(id='A12',component='复现包/SI',status='需要正常账户登录',detail='ETSD.2026.9190004；前轮侧栏可见 ZIP 后进入登录',next_step='作者/用户通过已有授权账户取得'),
 dict(id='S01',component='独立 SI',status='正文引用但未定位',detail='Dual-LS；前轮已查 arXiv、作者仓库及 source 路径',next_step='寻找作者附档或经作者公开渠道取得'),
 dict(id='X03',component='其他结果 SI',status='部分取得',detail='Implementation Details 已有；其余结果表未定位',next_step='核对出版社附件与作者材料'),
 dict(id='X10',component='独立 SI',status='正文引用但未定位',detail='Informed SNGP；前轮已查 arXiv 与代码库',next_step='查会议最终版附件'),
 dict(id='X14',component='出版社 ZIP / 版本比对',status='作者稿附录已含；最终版 ZIP 未取得',detail='作者稿 pp.36–44 有 Online Appendix，非完全缺附录',next_step='比对出版社附件和作者稿版本')]
csvwrite(RUN/'remaining_materials.csv',gaps)
failure='''# 当前下载失败与材料缺口

更新：2026-09-18 用户导入及补充材料重试后。

**本次目标中的未取得正文：0 篇。** C84、D07、S02、S03、S09、X11、X15 七个旧缺口均由用户提供全文解决；另新增用户前作 U01。这个数字仅针对已列明目标，不代表总库 6,853 条都有 PDF。

**本轮补充成功**：S09 的 5 页出版社 SI；X15 的 40 页公开 Peer Review File。U01 的 6 页 SI、X15 的 Methods / Extended Data 已在正文 PDF 内。审稿文件与实验 SI 分别登记。

## 仍未取得或待比对的材料

| ID | 材料 | 当前状态 | 下一步 |
|---|---|---|---|
'''
failure+='\n'.join(f"| {x['id']} | {x['component']} | {x['status']}；{x['detail']} | {x['next_step']} |" for x in gaps)
failure+='''

## 本轮失败尝试，但目标已通过别的路径解决

S09 ScienceDirect 页面返回 403；正文给出的 GitHub 仓库返回 404。Elsevier object API 返回 728 字节非 PDF，未登记为附件。CDN 则成功返回 412,272 字节、5 页的有效 Appendix，所以 S09 不再列入未完成材料。

其余 C84/D07/S02/S03/X11 的用户 PDF 中未识别到单独 SI；这表示本轮未找到附件，不等于证明附件不存在。无需为未知附件虚构下载失败条目。

原始请求日志见 `si_download_attempts.json`，此前各轮尝试仍在原过程目录，已加当前状态链接。
'''
(RUN/'DOWNLOAD_FAILURES_CURRENT.md').write_text(failure,encoding='utf8')

# Navigation points to current lists, while original selection workbooks remain historical.
for p,link in [(ROOT/'PROJECT_INDEX.md','TIV_Continual_Driving_World_Models_survey/process/user_import/2026-09-18/README.md'),(PROJECT/'PROJECT_MAP.md','process/user_import/2026-09-18/README.md'),(PROJECT/'Survey_paper/README.md','../process/user_import/2026-09-18/README.md'),(LIB/'README.md','../TIV_Continual_Driving_World_Models_survey/process/user_import/2026-09-18/README.md')]:
    backup(p);text=p.read_text(encoding='utf8') if p.exists() else ''
    p.write_text(f'> **当前文献状态（2026-09-18 用户导入）**：[归档与证据准备报告]({link})。8 篇用户正文已移入总库，7 个目标正文缺口解决；总库 6,853 条。新版项目登记 159 条（134 核心 + 24 检索增补 + 用户前作 1），不将全部登记项视为已完成纳入。以下旧轮次数字保留为历史。\n\n'+text,encoding='utf8')
p=PROJECT/'PROJECT_MAP.md';t=p.read_text(encoding='utf8').replace('134 行，A10/B31/C82/D11','134 行，A10/B31/C83/D10').replace('134 份；稳定 ID','140 份；稳定 ID').replace('134 份文件不等于 134 篇全文，含落地页与存根','本轮已修复 C84/D07 的全文源表示；其余原记录未重新精读').replace('| `evidence/_INDEX.md` | 历史生成索引 | 仍是旧分类，不作为当前计数来源 |','| `evidence/_INDEX.md` | 当前证据索引 | 已按当前核心账本刷新，补充项另列 |')
p.write_text(t,encoding='utf8')
(ROOT/'新增下载/README_已归档.md').write_text('本目录的 8 篇 PDF 已于 2026-09-18 移入 ../library/library/pdf/。\n\n原名、现名、SHA256 及移动记录见 ../TIV_Continual_Driving_World_Models_survey/process/user_import/2026-09-18/migration_manifest.csv。\n\n当前证据与引用整合见对应 README.md。\n',encoding='utf8')

# Build explicit reference fields rather than embedding volume/pages in the journal field.
bib=RUN/'imported_references.bib';s=bib.read_text(encoding='utf8')
for before,after in [
('journal = {Knowledge-Based Systems 258:110022}', 'journal = {Knowledge-Based Systems},\n  volume = {258},\n  pages = {110022}'),
('journal = {Pattern Recognition 179 (2026):113829}', 'journal = {Pattern Recognition},\n  volume = {179},\n  pages = {113829}'),
('journal = {Computer-Aided Civil and Infrastructure Engineering 49 (2026):100057}', 'journal = {Computer-Aided Civil and Infrastructure Engineering},\n  volume = {49},\n  pages = {100057}'),
('journal = {Nature 632:768–774}', 'journal = {Nature},\n  volume = {632},\n  pages = {768--774}'),
('booktitle = {IEEE ITSC 2023:5020–5026}', 'booktitle = {2023 IEEE 26th International Conference on Intelligent Transportation Systems (ITSC)},\n  pages = {5020--5026}')]:s=s.replace(before,after)
bib.write_text(s,encoding='utf8')
print('SI records, claim ledger, references and navigation updated.')
