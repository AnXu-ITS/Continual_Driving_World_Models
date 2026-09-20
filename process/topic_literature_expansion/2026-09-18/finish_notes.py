import csv,json,re
from collect import BASE,ROOT,norm
rows=json.loads((BASE/'candidates.json').read_text(encoding='utf-8'))
r=next(x for x in rows if x['id']=='X14')
r['version']='institutional author manuscript; placeholder 2013 citation, not final 2014 typeset version; pp36-44 online appendix included'
r['si_status']='manuscript_online_appendix_in_main_pp36-44; publisher_ZIP_not_obtained_version_unmatched'
for r in rows:
 if r['id']=='X15':r['attempts'] += [{'route':'curl_public_publisher_pdf','status':'timeout_partial_rejected','seconds':35,'bytes_received':1230909,'expected_bytes':9163939},{'route':'PMC_OA_API','status':'404'},{'route':'PMC_web','status':'browser_check'}]
(BASE/'candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
fields=list(dict.fromkeys(k for r in rows for k in r if k!='attempts'))
with (BASE/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
before=list(csv.DictReader((BASE/'backup/papers.csv').open(encoding='utf-8-sig')))
near=[]
for r in rows:
 a=set(norm(r['title']).split())
 for b in before:
  c=set(norm(b['title']).split());score=len(a&c)/len(a|c) if a|c else 0
  if score>=.80:near.append(dict(id=r['id'],paper_id=b['paper_id'],title=b['title'],jaccard=round(score,4)))
(BASE/'dedup_near_matches.json').write_text(json.dumps(near,ensure_ascii=False,indent=2),encoding='utf-8')
print('Near matches',[(x['id'],x['title'],x['jaccard']) for x in near],flush=True)

# Keep the exact query strings and primary-source discovery trail inspectable.
queries=[
 'autonomous driving prediction evaluation planning aware metrics closed loop prediction planning mismatch paper',
 'world models continual learning non stationary dynamics knowledge retention model based reinforcement learning 2025 2026',
 'value equivalence principle model based reinforcement learning model learning planning aware prediction',
 '"planning-aware" "prediction" "metrics" Ivanovic Pavone',
 '"Rethinking Trajectory Forecasting Evaluation" driving',
 '"Measuring What Matters" "Scenario-Driven" arxiv',
 '"Decision-Aware Model Learning" "survey"',
 '"Benchmarking Behavior Prediction Models in Gap Acceptance Scenarios"',
 '"A Unified View of Solving Objective Mismatch" model based reinforcement learning',
 '"autonomous driving" "conditional prediction" "causal confusion"',
 '"closed-loop" "simulation" "validation" "world models" driving 2026',
 '"continual" "world model" "driving" -site:reddit.com -site:researchgate.net -site:emergentmind.com',
 '"conditional" "forecasting" "causal" "driving" prediction',
 '"continual" "trajectory" "prediction" "2026" -site:researchgate.net',
 '"non-stationary" "world models" "context" "change" continual',
 '"Causal Confusion" "conditional" prediction driving',
 '"Interventional" "Motion Prediction" driving',
 '"Continual Learning Requires Evaluating Trajectories"',
 '"Informed Spectral Normalized Gaussian Processes for Trajectory Prediction" arxiv',
 '"UniSim" "Learning Interactive Real-World Simulators"',
 '"Waymax" "Simulator" autonomous driving',
 '"Understanding Concept Drift" adaptation survey Gama 2014',
 '"Continual Pedestrian Trajectory Learning" "Social Generative Replay"',
 '"UniSim: A Neural Closed-Loop Sensor Simulator"',
 '"A Survey on Concept Drift Adaptation" Gama pdf',
 '"Loss of plasticity in deep continual learning" nature',
 '"A trajectory prediction method based on continual learning with dynamic adjustment of feature weights"',
 '"World Models for Autonomous Driving: From Future Generation to Decision Making" arxiv',
 '"A trajectory prediction method" "dynamic adjustment" Wang continual',
 '"reviewCD_methods.pdf" Gama',
 'site:github.com/continental/kiwissen-bayesian-trajectory-prediction supplemental SNGP',
 'site:github.com/julianschumann/Framework-for-benchmarking-gap-acceptance supplementary',
 '"Loss of plasticity in deep continual learning" pdf pmc',
 '"A Survey on Concept Drift Adaptation" filetype:pdf Gama zliobaite',
]
(BASE/'search_log.json').write_text(json.dumps({'date':'2026-09-18','workflow':'targeted_multi_source_discovery_then_primary_verification','scholarly_mcp':'unavailable','api_preflight':'PubMed, Crossref, arXiv all reachable','queries':queries,'limitations':'Not an exhaustive systematic review. Search result snippets are discovery aids; substantive claims use primary pages or PDFs. No citation counts used for ranking.'},ensure_ascii=False,indent=2),encoding='utf-8')
