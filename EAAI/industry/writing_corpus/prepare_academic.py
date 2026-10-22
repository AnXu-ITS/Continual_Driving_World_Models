"""Record the bounded academic evidence reviewed for this corpus; no training."""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
DATE = '2026-10-16'
rows = {r['id']: r for r in csv.DictReader((ROOT/'EAAI/literature/literature_index.csv').open(encoding='utf-8-sig'))}
entries = [
 ('A09','https://arxiv.org/abs/2508.16512','2025-08-22','PDF pp.7–9,16–17; Tables 3–4; Appendix C.1','生成器适应与关键目标','驾驶视频适应中，作者分别测量视觉质量和关键参与者时空性质，考察固定缓冲的跨域回放。','单次驾驶域适应、开环组件实验；不是多阶段闭环驾驶保持。','生成器升级的保持目标'),
 ('A10','https://openaccess.thecvf.com/content/CVPR2024/html/Kang_Continual_Learning_for_Motion_Prediction_Model_via_Meta-Representation_Learning_and_CVPR_2024_paper.html','2024-06','PDF pp.3,6–8; Fig.2; Table 1','运动预测持续学习','CMP 结合元表示预训练和记忆缓冲保留，在 nuScenes 构造顺序更新并测新域与旧域预测。','轨迹预测组件，无 ego 动作条件或规划闭环；本轮官网403，依据已有PDF。','直接驾驶组件证据'),
 ('C17','https://arxiv.org/abs/2211.15944','2023-07-12','PDF pp.4–6; selective experience replay','持久回放','Continual-Dreamer 比较持久回放中的经验选择策略，以世界模型支持持续强化学习。','Minigrid/Minihack，不是车辆部署；风险分层回放是迁移建议。','基本回放机制'),
 ('C83','https://arxiv.org/abs/2607.19749','2026-07-22','PDF pp.3–6; component probes and recovery','组件级遗忘','作者在特定 Dreamer/MiniGrid 设置中报告模型与 actor 保持表现不同，并测试想象轨迹上的监督读回。','预印本、3 seeds、累积回放；不能外推所有驾驶系统。','分别评价模型和策略'),
 ('C85','https://arxiv.org/abs/2609.22055','2026-09-18','PDF pp.3–8; III-E; frozen-encoder diagnostic','组合复用与专家','该基准将动作和感知组合分开，比较模块化 dynamics；冻结 encoder 诊断使用全部任务的示范预训练。','机器人环境、未来任务信息和额外专家容量影响外推。','组合保持与表示瓶颈'),
 ('C86','https://arxiv.org/abs/2610.00722','2026-09-30','PDF pp.4–7,13; Sections 3,6','持久测试时训练','JEPA-TTT 持久更新潜在预测器并保持视觉表示和 reward head 固定；原文明确未测多次变化和旧域返回保持。','一次固定动力学变化；不是量产驾驶持续学习证据。','persistent 与 retention 分开'),
 ('D09','https://arxiv.org/abs/2610.03713','2026-10-02','PDF pp.3–5; Table 1; differential retention','保持与事实修订','该论点论文按知识有效时间区分保持和修订，并建议分别报告不变量回归和修订延迟。','协议建议，无原创定量训练实验。','避免奖励过时事实'),
 ('X15','https://www.nature.com/articles/s41586-024-07711-7','2024','PDF pp.5–8; continual backpropagation','长期可塑性','该研究分析长期学习中的可塑性损失，并通过选择性重置低效用单元维持学习能力。','通用监督/RL 设置；未证明驾驶 WM 适用。','新能力学习速度与旧域保持联合报告'),
]
claims=[]
sources=[]
for i,(lid,url,date,locator,topic,claim,limit,use) in enumerate(entries,1):
    row=rows[lid]; pdf=ROOT/row['portable_pdf_path']
    sources.append(dict(id='literature:'+lid,title=row['title'],url=url,date=date,accessed_date=DATE,
        local_pdf=row['portable_pdf_path'].replace('\\','/'),sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        verification='archived_pdf_key_passages_checked; official_web_checked' if lid!='A10' else 'archived_pdf_key_passages_checked; official_web_403; CVF_index_metadata_checked',
        verification_scope=locator,publication_note='Use the explicitly cited version; workshop author reports are not main-conference verification.'))
    claims.append(dict(id=f'A{i:02d}',entity=row['title'],topic=topic,claim_zh=claim,evidence_type='research_author_report' if lid!='D09' else 'position_paper_proposal',source_ids=['literature:'+lid],source_urls=[url],
        local_locators=[row['portable_pdf_path'].replace('\\','/')+' | '+locator],cl_status='scoped_research_evidence',limitation=limit,survey_use=use,checked_date=DATE))
extra=[
 ('EWC','Overcoming catastrophic forgetting in neural networks','https://arxiv.org/abs/1612.00796','2017','选择性限制旧任务重要参数的变化，是参数正则化机制参照。','通用分类/Atari；不能用来证明某企业采用 EWC。'),
 ('DER','Dark Experience for General Continual Learning: a Strong, Simple Baseline','https://arxiv.org/abs/2004.07211','2020','DER 用历史输出回放结合蒸馏与正则化，是函数保持的基线参照。','原方法针对分类输出；向世界模型迁移需另定义目标与有效时间。')]
for i,(key,title,url,date,claim,limit) in enumerate(extra,9):
    sources.append(dict(id='method:'+key,title=title,url=url,date=date,accessed_date=DATE,verification='official_abstract_and_metadata_checked',verification_scope='Abstract; no full-text experiment audit'))
    claims.append(dict(id=f'A{i:02d}',entity=key,topic='持续学习基础机制',claim_zh=claim,evidence_type='research_method_abstract',source_ids=['method:'+key],source_urls=[url],local_locators=['Online primary abstract; no new local PDF'],cl_status='mechanism_reference_only',limitation=limit,survey_use='机制比较，不作厂商归属证据',checked_date=DATE))
(BASE/'academic.sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
(BASE/'academic.claims.json').write_text(json.dumps(claims,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'academic_sources':len(sources),'academic_claims':len(claims)},ensure_ascii=False))
