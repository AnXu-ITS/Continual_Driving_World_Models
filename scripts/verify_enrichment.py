"""Check the additive research release; optionally verify private local source hashes."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from build_catalog import ROOT, read_json, read_csv


def verify(local_sources=False):
    errors = []
    def check(ok, message):
        if not ok:
            errors.append(message)
    base = 'research/reading_20261024/'
    coding = read_json(base + 'coding.json')
    updates = read_json('catalog/literature_updates_20261024.json')
    papers = {p['original_id']: p for p in read_csv('catalog/literature.csv')}
    expected_old = {'S01','S04','S05','S06','S07','S08'} | {f'X{i:02d}' for i in range(1,11)} | {'X12','X13','X14'}
    check(expected_old <= coding.keys(), 'Missing original pending-paper coding')
    check(len(coding) == 46, 'Targeted review count drift')
    check(len(updates['additions']) == 19, 'New-source count drift')
    check('N19' not in papers, 'Unverified N19 candidate must not be silently admitted')
    check(papers['C90']['core_claim_eligible'] == 'false', 'C90 must not support core claims')
    check(papers['N08']['pdf_availability'] == 'html_reviewed' and not papers['N08']['pdf_local_path'], 'HTML review misclassified as PDF')
    check('2110.03270' in papers['X01']['identifier'], 'X01 truncated identifier')
    check('2310.08710' in papers['X08']['identifier'], 'X08 truncated identifier')
    for k in ['B13','C08','C18','C27','C29','C32','C48','C66','C71','C82']:
        check(bool(re.fullmatch(r'(?:19|20)\d{2}',papers[k]['year'])), 'Unresolved year: '+k)
    check(papers['N12']['title'] != papers['D01']['title'] or papers['N12']['authors'] != papers['D01']['authors'], 'N12 identity conflated with D01')
    for key, row in coding.items():
        check(key in papers, 'Coding references missing paper '+key)
        for field in ['review_scope','role','method','update_object','protocol','retention','closed_loop','budget','finding','limitations','locators']:
            check(bool(row.get(field)), 'Empty coding field: '+key+'/'+field)
        check(isinstance(row['persistent'],bool) or row['persistent'] in {
            'varies_by_reviewed_study', 'varies_by_study', 'reset_and_lifelong_variants_reported'
        }, 'Unknown persistence category: '+key)
        check((ROOT/papers[key]['evidence_path']).is_file(), 'Missing review note '+key)
    for r in read_json(base+'navigation_provenance.json'):
        p=ROOT/r['archive_path']
        check(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==r['original_sha256'], 'Lost previous navigation bytes: '+r['path'])
    for rel in read_json(base+'added_extractions.json'):
        check((ROOT/rel).is_file(), 'Missing new extraction: '+rel)
    # Generated bibliographies: unique keys, exact subset and balanced entry braces.
    for name, expected in [('reviewed_sources.bib',set(coding)),('working_library.bib',set(papers))]:
        text=(ROOT/base/name).read_text(encoding='utf-8')
        keys=re.findall(r'^@\w+\{([^,]+),',text,re.M)
        check(len(keys)==len(set(keys)) and set(keys)==expected, 'Bibliography key mismatch: '+name)
        depth=0
        for char in text:
            if char=='{':depth+=1
            elif char=='}':depth-=1
            if depth<0:break
        check(depth==0, 'Unbalanced bibliography braces: '+name)
    # Follow every local link in new authored notes, not third-party source extractions.
    authored=list((ROOT/base).rglob('*.md'))+[ROOT/'EAAI/industry/updates_20261024/ANALYSIS.md']
    for p in authored:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            target=target.strip('<>').split('#')[0]
            if target and not re.match(r'^[a-z]+:',target):
                check((p.parent/target).exists(), 'Broken reading-package link: '+str(p.relative_to(ROOT))+' -> '+target)
    sources=read_json('EAAI/industry/updates_20261024/sources.json')['sources']
    ids={x['id'] for x in sources}
    check(len(ids)==22, 'Industry source count/identity mismatch')
    claims=read_json('EAAI/industry/updates_20261024/claims.json')
    check(len(claims)==21, 'Industry claim count drift')
    for c in claims:
        check(set(c['source_ids']) <= ids, 'Missing industry source '+c['id'])
        check(bool(c['local_locators']) and bool(c['limitation']), 'Claim lacks locator/limit '+c['id'])
        check((ROOT/c['corpus_file']).exists(),'Claim missing analysis file '+c['id'])
    industry_claim_ids={c['id'] for c in claims}
    for c in read_json(base+'claim_evidence.json')['claims']:
        check(bool(c['limit']), 'Core claim lacks limit '+c['id'])
        for key in c['paper_ids']:
            check(key in coding and papers[key]['core_claim_eligible']=='true', 'Unverified core claim source '+c['id']+'/'+key)
        check(set(c.get('industry_claim_ids',[])) <= industry_claim_ids, 'Missing industrial bridge '+c['id'])
    checked=0
    for s in read_json(base+'source_manifest.json')['papers']:
        if s['id']=='N08':continue
        check(bool(s.get('source_sha256')) and s.get('local_path','').endswith('.pdf'),'Missing PDF provenance '+s['id'])
        if local_sources:
            path=ROOT.parent/s['local_path']
            check(path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==s['source_sha256'],'Local source hash mismatch '+s['id'])
            checked+=1
    summary=read_json('catalog/summary.json')
    check(summary['new_training_runs']==0 and summary['new_hardware_runs']==0,'Enrichment must not imply new experiments')
    report={'passed':not errors,'targeted_reviews':len(coding),'new_papers':len(updates['additions']),'local_source_pdfs_checked':checked,'errors':errors}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-sources',action='store_true')
    args=p.parse_args()
    raise SystemExit(0 if verify(args.local_sources) else 1)
