import hashlib,json,re,zipfile
from pathlib import Path
from pypdf import PdfReader

BASE=Path(__file__).resolve().parent
out=[]
for p in (BASE/'downloads').rglob('*.pdf'):
 ident=p.relative_to(BASE/'downloads').parts[0]
 data=p.read_bytes()
 is_si='SupportingInformation' in p.parts
 r={'id':ident,'kind':'supporting_pdf' if is_si else 'main','path':str(p),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'header_valid':data.startswith(b'%PDF')}
 try:
  pdf=PdfReader(p)
  pages=[page.extract_text() or '' for page in pdf.pages]
  text='\n\n'.join(f'<!-- PDF page {i+1} -->\n\n{t}' for i,t in enumerate(pages))
  text=re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]','',text)
  dest=BASE/'extracted_text'/f'{ident}{"_SI" if is_si else ""}.md';dest.parent.mkdir(exist_ok=True)
  dest.write_text(f'# {ident} — PDF text extraction\n\nSource: {p.name}\n\n{text}',encoding='utf-8')
  r.update(pages=len(pages),text_chars=len(text),first_page=pages[0][:2300],text_path=str(dest))
 except Exception as e:r['error']=str(e)
 out.append(r)
 print(ident,r.get('pages'),r.get('bytes'),r.get('first_page','')[:350].replace('\n',' '))
for p in (BASE/'downloads').rglob('*.zip'):
 with zipfile.ZipFile(p) as z:
  r={'id':'C78','kind':'SI','path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'zip_crc_failure':z.testzip(),'entries':z.namelist()}
  out.append(r);print('ZIP',len(r['entries']),r['entries'][:30])
(BASE/'verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
