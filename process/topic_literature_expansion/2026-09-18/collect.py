"""Bounded topic-driven OA collection. Existing SI authorization applies; no login automation."""
import csv, json, re, hashlib, io, urllib.request, concurrent.futures, time
from pathlib import Path
from pypdf import PdfReader

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]
def item(i,title,authors,year,venue,doi,arxiv,url,pdf,role,priority,why):
 return dict(id=i,title=title,authors=authors,year=year,venue=venue,doi=doi,arxiv_id=arxiv,source_url=url,pdf_url=pdf,role=role,priority=priority,why=why)
ITEMS=[
item('X01','Injecting Planning-Awareness into Prediction and Detection Evaluation','Boris Ivanovic; Marco Pavone',2022,'IEEE IV 2022; preprint 2021','','2110.03270','https://arxiv.org/abs/2110.03270','https://arxiv.org/pdf/2110.03270','B-evaluation','P0','规划敏感性与误差后果非对称；限制预测精度不等于规划价值的创新表述'),
item('X02','Measuring What Matters: Scenario-Driven Evaluation for Trajectory Predictors in Autonomous Driving','Longchao Da; David Isele; Hua Wei; Manish Saroya',2026,'AAAI 40(1):184–192','10.1609/aaai.v40i1.36978','2512.12211','https://ojs.aaai.org/index.php/AAAI/article/view/36978','https://ojs.aaai.org/index.php/AAAI/article/download/36978/40940','B-evaluation','P0','场景关键性、预测准确性与多样性的联合评价；直接实验近邻'),
item('X03','Benchmarking Behavior Prediction Models in Gap Acceptance Scenarios','Julian F. Schumann; Jens Kober; Arkady Zgonnikov',2023,'IEEE TIV 8(3):2580–2591','10.1109/TIV.2023.3244280','','https://doi.org/10.1109/TIV.2023.3244280','https://pure.tudelft.nl/ws/portalfiles/portal/151969080/Benchmarking_Behavior_Prediction_Models_in_Gap_Acceptance_Scenarios.pdf','B-evaluation','P0','间隙接受场景、评价时刻与错误非对称；最贴近 SUMO 并线案例'),
item('X04','Task-Relevant Failure Detection for Trajectory Predictors in Autonomous Vehicles','Alec Farid; Sushant Veer; Boris Ivanovic; Karen Leung; Marco Pavone',2023,'CoRL 2022; PMLR 205:1959–1969 (2023)','','','https://proceedings.mlr.press/v205/farid23a.html','https://proceedings.mlr.press/v205/farid23a/farid23a.pdf','B-evaluation','P0','将预测误差传到规划代价；区分一般异常与决策有害错误'),
item('X05','The Value Equivalence Principle for Model-Based Reinforcement Learning','Christopher Grimm; Andre Barreto; Satinder P. Singh; David Silver',2020,'NeurIPS 2020','','2011.03506','https://papers.nips.cc/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html','https://arxiv.org/pdf/2011.03506','C-theory','P0','保持目标依赖策略与价值函数集合；说明固定规划接口下的局部结论'),
item('X06','A Unified View on Solving Objective Mismatch in Model-Based Reinforcement Learning','Ran Wei; Nathan Lambert; Anthony McDonald; Alfredo Garcia; Roberto Calandra',2024,'TMLR 2024; arXiv first 2023','','2310.06253','https://openreview.net/forum?id=tQVZgvXhZb','https://arxiv.org/pdf/2310.06253','D-neighbor-survey','P0','现有目标失配分类；新意必须是持续版本与历史情境审计而非重述失配'),
item('X07','Validate the Dream Before You Trust Its Verdict: Admissibility for World-Model Simulators','Christian Oefinger; Finn Rasmus Schafer; Korbinian Moller; Mattia Piccinini; Johannes Betz',2026,'RSS 2026 Robot World Models Workshop; arXiv','','2607.07196','https://arxiv.org/abs/2607.07196','https://arxiv.org/pdf/2607.07196','B-evaluation','P0','学习型模拟器自身需验证；不能把自评分当独立闭环证据'),
item('X08','Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research','Cole Gulino et al.',2023,'NeurIPS Datasets and Benchmarks 2023','','2310.08710','https://arxiv.org/abs/2310.08710','https://arxiv.org/pdf/2310.08710','B-platform','P1','对象状态驾驶实验的相关底座；指出策略可过拟合仿真交通参与者'),
item('X09','UniSim: A Neural Closed-Loop Sensor Simulator','Ze Yang; Yun Chen; Jingkang Wang; Sivabalan Manivasagam; Wei-Chiu Ma; Anqi Joyce Yang; Raquel Urtasun',2023,'CVPR 2023','','2308.01898','https://arxiv.org/abs/2308.01898','https://openaccess.thecvf.com/content/CVPR2023/papers/Yang_UniSim_A_Neural_Closed-Loop_Sensor_Simulator_CVPR_2023_paper.pdf','B-simulation','P2','区分传感器重渲染、行为反应和持续更新；不是同名通用 UniSim'),
item('X10','Informed Spectral Normalized Gaussian Processes for Trajectory Prediction','Christian Schlauch; Christian Wirth; Nadja Klein',2024,'ECAI 2024','10.3233/FAIA240843','2403.11966','https://arxiv.org/abs/2403.11966','https://arxiv.org/pdf/2403.11966','A-adjacent-provisional','P1','概率先验与无需回放/扩容的知识迁移；历史保持是否验证须单列'),
item('X11','A trajectory prediction method based on continual learning with dynamic adjustment of feature weights','Zhikai Wang; Liuyang Han; Zhiwei Wu; Zuowei Li; Fazhan Tao; Jun Wang',2026,'Computer-Aided Civil and Infrastructure Engineering','10.1016/j.cacaie.2026.100057','','https://www.sciencedirect.com/science/article/pii/S1093968726030367','','A-pending','P1','新的直接车辆预测候选；需要核对持续更新与历史回测，不能凭题名纳入'),
item('X12','Continual Pedestrian Trajectory Learning With Social Generative Replay','Ya Wu; Ariyan Bighashdel; Guang Chen; Gijs Dubbelman; Pavol Jancura',2023,'IEEE RAL 8(2):848–855','10.1109/LRA.2022.3231833','','https://research.tue.nl/en/publications/continual-pedestrian-trajectory-learning-with-social-generative-r/','https://pure.tue.nl/ws/files/273673573/Continual_Pedestrian_Trajectory_Learning_With_Social_Generative_Replay.pdf','C-prediction-transfer','P1','交互场景级伪回放，补齐生成回放谱系；非车辆闭环直接证据'),
item('X13','World Models for Autonomous Driving: From Future Generation to Decision Making','Han Huang; Dingkang Yang; Lulu Guo; Jing Cheng; Yang Liu; Victor C. M. L. Leung; Hong Chen',2026,'SSRN preprint','10.2139/ssrn.6827179','','https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6827179','','D-neighbor-survey-pending','P0','直接竞争定位：生成未来到决策；需要逐节比较后再声明综述差异'),
item('X14','A Survey on Concept Drift Adaptation','Joao Gama; Indre Zliobaite; Albert Bifet; Mykola Pechenizkiy; Abdelhamid Bouchachia',2014,'ACM Computing Surveys 46(4), Article 44','10.1145/2523813','','https://doi.org/10.1145/2523813','https://www.liaad.up.pt/area/jgama/reviewCD_methods.pdf','D-conceptual','P1','分开输入分布变化与条件机制变化；循环复现与失效旧知识的定义底座'),
item('X15','Loss of plasticity in deep continual learning','Shibhansh Dohare; J. Fernando Hernandez-Garcia; Qingfeng Lan; Parash Rahman; A. Rupam Mahmood; Richard S. Sutton',2024,'Nature 632:768–774','10.1038/s41586-024-07711-7','','https://www.nature.com/articles/s41586-024-07711-7','https://www.nature.com/articles/s41586-024-07711-7.pdf','C-diagnostic','P1','区分旧知识遗忘与新任务学习能力下降；三阶段不足以证明长期可塑性')
]
STOP=set('a an the in of for on to and with by et al'.split())
def norm(s): return ' '.join(x for x in re.findall(r'[a-z0-9]+',s.lower()) if x not in STOP)
def fetch(url):
 req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (research literature collection)','Accept':'application/pdf,text/html,application/json'})
 with urllib.request.urlopen(req,timeout=40) as r: return r.read(),dict(r.headers),r.url
def validate(data):
 if not data.startswith(b'%PDF'): raise ValueError('response is not PDF')
 reader=PdfReader(io.BytesIO(data)); texts=[p.extract_text() or '' for p in reader.pages]
 if not texts or sum(map(len,texts))<200: raise ValueError('no usable text')
 return texts
def run(row):
 out=dict(row); out['si_status']='not_systematically_checked'; attempts=[]
 matches=[r for r in DATABASE if (row['doi'] and row['doi'].lower()==r['doi'].lower()) or (row['arxiv_id'] and row['arxiv_id']==r['arxiv_id']) or norm(row['title'])==norm(r['title'])]
 out['library_match_ids']='|'.join(r['paper_id'] for r in matches)
 out['in_library_before']=bool(matches)
 out['in_selected_134']=any(norm(r['title'])==norm(row['title']) for r in CORE)
 out['in_previous_9']=any(norm(r['title'])==norm(row['title']) for r in PREVIOUS)
 data=None
 for r in matches:
  p=ROOT/'library'/r['local_pdf_path'] if r['local_pdf_path'] else None
  if p and p.is_file():
   try: data=p.read_bytes(); texts=validate(data); out.update(local_pdf_path=str(p),download_status='reused_valid_existing');break
   except Exception as e: attempts.append({'route':'existing','error':str(e)});data=None
 if data is None and row['pdf_url']:
  try:
   data,headers,url=fetch(row['pdf_url']);texts=validate(data)
   target=ROOT/'library/library/pdf'/f"{row['year']}_{row['id']}_{re.sub('[^A-Za-z0-9]+','_',row['title'])[:100]}.pdf"
   if target.exists() and target.read_bytes()!=data: raise ValueError('refuse overwrite')
   target.write_bytes(data);out.update(local_pdf_path=str(target),download_status='downloaded_valid',resolved_pdf_url=url)
   attempts.append({'route':'public_http','url':row['pdf_url'],'status':'verified_pdf'})
  except Exception as e: attempts.append({'route':'public_http','url':row['pdf_url'],'error':str(e)});data=None
 if data is None: out.update(download_status='not_attempted_no_verified_pdf_url' if not row['pdf_url'] else 'failed',local_pdf_path='')
 else:
  out.update(pages=len(texts),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
  (BASE/'text'/f"{row['id']}.md").write_text('\n\n'.join(f'## PDF page {i+1}\n\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
  out['title_check_preview']=texts[0][:500].replace('\n',' ')
 if row['doi']:
  try:
   raw,_,_=fetch('https://api.crossref.org/works/'+row['doi']); meta=json.loads(raw)['message']
   (BASE/'metadata'/f"{row['id']}_crossref.json").write_bytes(raw)
   out['crossref_title']='; '.join(meta.get('title',[]));out['crossref_abstract']=meta.get('abstract','')
  except Exception as e: attempts.append({'route':'crossref','error':str(e)})
 out['attempts']=attempts
 print(out['id'],out['download_status'],out['in_library_before'],out.get('pages',''),flush=True)
 return out
if __name__=='__main__':
 for sub in ('text','metadata'): (BASE/sub).mkdir(exist_ok=True,parents=True)
 DATABASE=list(csv.DictReader((ROOT/'library/database/papers.csv').open(encoding='utf-8-sig')))
 CORE=list(csv.DictReader((ROOT/'TIV_Continual_Driving_World_Models_survey/project_audit/2026-09-18/study_manifest.csv').open(encoding='utf-8-sig')))
 PREVIOUS=list(csv.DictReader((BASE.parents[1]/'literature_repair/2026-09-18/supplement_candidates.csv').open(encoding='utf-8-sig')))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(run,ITEMS))
 (BASE/'candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 keys=list(dict.fromkeys(k for r in rows for k in r if k!='attempts'))
 with (BASE/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
 print('TOTAL',len(rows),'IN_LIBRARY',sum(r['in_library_before'] for r in rows),'SELECTED',sum(r['in_selected_134'] for r in rows),flush=True)
