"""Assemble an offline, searchable evidence corpus and validate its local links."""
import csv
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import unquote

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
DATE = '2026-10-16'
required=['id','entity','topic','claim_zh','evidence_type','source_ids','source_urls','local_locators','cl_status','limitation','survey_use']
claims=[]
inputs=sorted(BASE.glob('*.claims.json'))+sorted((BASE/'companies').glob('*.claims.json'))
for p in inputs:
    data=json.loads(p.read_text(encoding='utf-8-sig'))
    if isinstance(data,dict):data=data.get('claims',data.get('records',[]))
    for c in data:
        assert all(k in c for k in required),(p,c.get('id'),'missing fields')
        assert c['claim_zh'] and c['source_urls'] and c['limitation'],(p,c['id'],'empty core fields')
        for field in ['source_ids','source_urls','local_locators']:
            if isinstance(c[field],str):c[field]=[c[field]]
        assert all(u.startswith(('http://','https://')) for u in c['source_urls']),(p,c['id'],'invalid URL')
        c['corpus_file']=p.relative_to(BASE).as_posix()
        c.setdefault('checked_date',DATE)
        claims.append(c)
assert len({c['id'] for c in claims})==len(claims),'duplicate claim IDs'

sources=[]
for p in sorted(BASE.glob('*.sources.json'))+sorted((BASE/'companies').glob('*.sources.json')):
    data=json.loads(p.read_text(encoding='utf-8-sig'))
    if isinstance(data,dict):data=data.get('sources',data.get('records',[]))
    for s in data:
        s['corpus_file']=p.relative_to(BASE).as_posix()
        sources.append(s)

catalog=list(csv.DictReader((BASE.parent/'materials/catalog.csv').open(encoding='utf-8-sig')))
for s in catalog:s['id']='materials:'+s['id']
registry={'checked_date':DATE,'scope':'Targeted case corpus; not a systematic industry census',
 'archived_materials':catalog,'current_checks_and_academic_sources':sources}
(BASE/'source_registry.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
(BASE/'claims.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in claims),encoding='utf-8')

# BibTeX entries are citation-entry locators, not a claim that publication metadata was fully audited.
bib=(BASE.parent/'materials/sources.bib').read_text(encoding='utf-8-sig')
seen_urls=set(re.findall(r'url\s*=\s*\{([^}]+)\}',bib))
for n,s in enumerate(sources,1):
    url=s.get('url') or s.get('URL')
    if not url or url in seen_urls:continue
    seen_urls.add(url)
    title=str(s.get('title','Primary source')).replace('{','').replace('}','')
    bib+=f'\n@misc{{corpus_extra_{n:03d},\n  title = {{{title}}},\n  url = {{{url}}},\n  note = {{Checked {DATE}; source-specific verification scope in source_registry.json; finalize publication metadata before submission}}\n}}\n'
(BASE/'corpus_sources.bib').write_text(bib,encoding='utf-8')

docs=[('SURVEY_ANALYSIS.md','分析主稿'),('CONTINUAL_LEARNING_BRIDGE.md','持续学习算法桥接'),('EVALUATION_PROTOCOL.md','更新后评价协议'),('WRITING_PARAGRAPHS.md','英文写作段落'),('companies/technical_models.md','小鹏 · 小米 · WorldEngine'),('companies/simulation_fleet.md','Wayve · Waymo · NVIDIA'),('companies/production_evidence.md','蔚来 · Momenta · 华为 · 理想 · Tesla')]
links=''.join(f'<a href="{html.escape(p)}">{html.escape(title)}</a>' for p,title in docs)
payload=json.dumps(claims,ensure_ascii=False).replace('</','<\\/')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>自动驾驶世界模型 · 写作语料库</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#172a3a;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}header{background:#102f42;color:#fff;padding:42px max(5vw,20px) 32px}header small{color:#a3d6db;letter-spacing:.12em}h1{font-size:32px;line-height:1.3;margin:8px 0 12px}header p{max-width:880px;color:#d2e2eb;margin:8px 0}main{max-width:1250px;margin:auto;padding:24px}nav{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:24px}nav a{color:#174c66;background:white;padding:8px 14px;border-radius:7px;text-decoration:none;border:1px solid #cbdde4}.controls{display:flex;gap:12px;flex-wrap:wrap;position:sticky;top:0;background:#f3f6f8;padding:12px 0;z-index:2}input,select{padding:12px;border:1px solid #abc1cc;border-radius:7px;font:inherit;background:white;min-width:180px}input{flex:1 1 280px;min-width:0;width:100%}select{width:280px;max-width:100%;min-width:0}#entity{width:340px}.controls>*{max-width:100%}#count{margin:10px 0 18px;color:#536a78}.card{overflow-wrap:anywhere;min-width:0;background:white;border:1px solid #d4e0e5;border-radius:10px;padding:23px;margin-bottom:16px}.meta{font-size:13px;color:#526d7a;overflow-wrap:anywhere}.badge{display:inline-block;background:#e5f2f3;color:#1c6269;border-radius:4px;padding:2px 7px;margin-right:7px}.card h2{font-size:19px;line-height:1.45;margin:9px 0}.claim{font-size:17px}.detail{display:grid;grid-template-columns:100px 1fr;gap:5px 14px;margin-top:12px}.detail b{color:#526d7a;font-size:14px}.detail span{overflow-wrap:anywhere}a{color:#096e96}details{border-top:1px solid #e2e9ed;padding-top:10px;margin-top:14px}summary{cursor:pointer;color:#33647d}.sources a{margin-right:14px;word-break:break-all}.empty{padding:40px;text-align:center;background:white;border-radius:10px}footer{font-size:13px;color:#617782;margin:32px 0} @media(max-width:600px){h1{font-size:26px}.detail{grid-template-columns:1fr}.controls{position:static}.card{padding:17px}}</style>
<header><small>RESEARCH CORPUS / 2026-10-16</small><h1>自动驾驶世界模型：从产业应用到持续学习</h1><p>按论断查找算法机制、更新对象、证据范围与 survey 用法。来源事实、作者报告与迁移建议分别保留；没有运行企业模型或新增实验。</p></header>
<main><nav>DOC_LINKS</nav><div class="controls"><input id="q" aria-label="搜索语料" placeholder="搜索企业、遗忘、缓存、后训练、闭环、OTA…"><select id="entity" aria-label="筛选主体"><option value="">全部企业 / 方法</option></select><select id="kind" aria-label="筛选证据类型"><option value="">全部证据类型</option></select><button id="reset" style="border:1px solid #abc1cc;border-radius:7px;padding:10px 15px;background:white;cursor:pointer">重置</button></div><div id="count" role="status" aria-live="polite"></div><section id="cards"></section><footer>本库是定向案例研究，不代表行业普查或独立性能认证。PDF 页码使用文件页序；TXT 行号以各分册说明为准。<br>结构化文件：<a href="claims.jsonl">claims.jsonl</a> · <a href="source_registry.json">来源登记</a> · <a href="corpus_sources.bib">BibTeX 入口</a> · <a href="validation.json">完整性检查</a></footer></main>
<script id="data" type="application/json">PAYLOAD</script><script>
const data=JSON.parse(document.getElementById('data').textContent),q=document.getElementById('q'),entity=document.getElementById('entity'),kind=document.getElementById('kind'),cards=document.getElementById('cards');
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
for(const [el,key] of [[entity,'entity'],[kind,'evidence_type']])for(const v of [...new Set(data.map(d=>d[key]))].sort()){const o=document.createElement('option');o.value=v;o.textContent=v;el.appendChild(o)}
function render(){const terms=q.value.toLowerCase().trim().split(/\\s+/).filter(Boolean),r=data.filter(d=>(!entity.value||d.entity===entity.value)&&(!kind.value||d.evidence_type===kind.value)&&terms.every(t=>JSON.stringify(d).toLowerCase().includes(t)));document.getElementById('count').textContent=`显示 ${r.length} / ${data.length} 条论断`;cards.innerHTML=r.length?r.map(d=>`<article class="card"><div class="meta"><span class="badge">${esc(d.id)}</span>${esc(d.evidence_type)} · ${esc(d.topic)}</div><h2>${esc(d.entity)}</h2><p class="claim">${esc(d.claim_zh)}</p><div class="detail"><b>持续学习判断</b><span>${esc(d.cl_status)}</span><b>使用边界</b><span>${esc(d.limitation)}</span><b>Survey 用法</b><span>${esc(d.survey_use)}</span></div><details><summary>出处与定位</summary><p>${esc(d.source_ids.join(' · '))}</p><p>${esc(d.local_locators.join(' / '))}</p><div class="sources">${d.source_urls.map((u,i)=>`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">原始来源 ${i+1}</a>`).join('')}</div><p class="meta">本轮记录：${esc(d.checked_date)} · ${esc(d.corpus_file)}</p></details></article>`).join(''):'<div class="empty">未找到匹配语料；可更换关键词或重置筛选。</div>'}
q.addEventListener('input',render);entity.addEventListener('change',render);kind.addEventListener('change',render);document.getElementById('reset').addEventListener('click',()=>{q.value='';entity.value='';kind.value='';render()});render();
</script></html>'''.replace('DOC_LINKS',links).replace('PAYLOAD',payload)
(BASE/'index.html').write_text(page,encoding='utf-8')
errors=[]
link_count=0
for p in list(BASE.glob('*.md'))+list((BASE/'companies').glob('*.md')):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
        target=target.strip('<>')
        if target.startswith(('http','mailto:','#')):continue
        target=unquote(target.split('#')[0])
        target=re.sub(r':\d+(?:-\d+)?$','',target)
        if not target:continue
        link_count+=1
        resolved=Path(target) if re.match(r'^[A-Za-z]:',target) else p.parent/target
        if resolved.resolve()==(BASE/'validation.json').resolve():continue
        if not resolved.exists():errors.append({'file':p.relative_to(BASE).as_posix(),'target':target})
known_ids={s['id'] for s in catalog+sources if 'id' in s}
unresolved=[{'claim':c['id'],'source':s} for c in claims for s in c['source_ids'] if s not in known_ids]
assert not unresolved,unresolved
manifest={p.relative_to(BASE).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in BASE.rglob('*') if p.is_file() and p.name not in ['validation.json'] and '__pycache__' not in p.parts}
report={'checked_date':DATE,'claim_count':len(claims),'entity_count':len(set(c['entity'] for c in claims)), 'claim_input_files':len(inputs),'current_check_records':len(sources),'archived_material_count':len(catalog),'local_markdown_links_checked':link_count,'broken_local_links':errors,'unresolved_source_ids':unresolved,'duplicate_claim_ids':False,'files':manifest,'scientific_scope':'Schema/link/hash validation only; not independent experimental reproduction.'}
(BASE/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='files'},ensure_ascii=False,indent=2))
if errors:raise SystemExit(1)
