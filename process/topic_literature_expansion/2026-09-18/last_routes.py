import json, re, urllib.parse
from collect import BASE, fetch
from followup import work

rows=[work(('X14','main','https://eprints.bournemouth.ac.uk/22491/1/ACM%20computing%20surveys.pdf'))]
for name,url in [
 ('X03_repository','https://api.github.com/repos/julianschumann/Framework-for-benchmarking-gap-acceptance/git/trees/main?recursive=1'),
 ('X09_cvpr','https://openaccess.thecvf.com/content/CVPR2023/html/Yang_UniSim_A_Neural_Closed-Loop_Sensor_Simulator_CVPR_2023_paper.html'),
 ('X15_pmc_oa','https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC11338828'),
]:
 try:
  data,headers,resolved=fetch(url)
  (BASE/'metadata'/f'{name}.txt').write_bytes(data)
  s=data.decode('utf-8','replace')
  if name=='X03_repository': print(name,[v['path'] for v in json.loads(s).get('tree',[]) if re.search('supp|\.pdf$|\.zip$',v['path'],re.I)],flush=True)
  elif name=='X09_cvpr': print(name,re.findall(r'href=["\']([^"\']+(?:supp|Supplement)[^"\']*)',s),flush=True)
  else:print(name,s[:1500],flush=True)
 except Exception as e:print(name,str(e),flush=True)
(BASE/'last_downloads.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
