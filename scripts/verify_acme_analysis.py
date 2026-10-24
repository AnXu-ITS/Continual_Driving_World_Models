"""Validate source traceability, arithmetic scope, current math text and local hashes."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from build_acme_analysis import ROOT, BASE, build, load


def verify(local_sources=False):
    errors=[]
    def check(ok,msg):
        if not ok:errors.append(msg)
    for name,text in build().items():
        p=BASE/name
        check(p.exists() and p.read_text(encoding='utf-8')==text,'Stale ACME output '+name)
    sources=load('sources.json')['sources'];ids={x['id'] for x in sources}
    check(len(ids)==len(sources),'Duplicate source IDs')
    resources=load('resource_evidence.json')['rows']
    interfaces=load('interface_cases.json')['cases']
    claims=load('analysis_claims.json')['claims']
    coding=load('coding.json')
    check(set(coding)=={'N21'},'ACME reading snapshot changed without review')
    for row in coding.values():
        for field in ['review_scope','role','method','protocol','retention','budget','finding','limitations','locators']:
            check(bool(row.get(field)),'Missing N21 coding field '+field)
    check(len(resources)==22,'Resource-row count drift')
    check(len(interfaces)==7,'Interface-case count drift')
    check(len(claims)==12,'Analysis-claim count drift')
    for r in resources:
        check(set(r['source_ids'])<=ids,'Unresolved resource source '+r['id'])
        for field in ['locator','hardware','precision','workload','measurement','reported_values','included_work','excluded_or_unclear_work','not_reported_in_cited_scope','comparison_rule']:
            check(bool(r.get(field)),'Missing resource condition '+r['id']+'/'+field)
        check(r['provenance']=='author_report' and not r['independent_replication'],'Resource falsely promoted '+r['id'])
    for c in interfaces:
        check(set(c['source_ids'])<=ids and bool(c['claim_limit']),'Unbounded interface case '+c['id'])
    for c in claims:
        check(set(c['source_ids'])<=ids and bool(c['limit']),'Unbounded analysis claim '+c['id'])
        check((BASE/c['document']).is_file(),'Missing claim document '+c['id'])
    derived=load('derived_resource_checks.json')
    for row in derived['scaling']:
        source=next(r for r in resources if r['id']==row['row_id'])
        expected=source['frames_per_camera_per_chunk']*1000/source['chunk_ms']
        if not row['fps_matches_time_with_integer_rounding_allowance']:
            check(source['id']=='R04_MV_8' and '209ms' in (BASE/'DERIVED_RESOURCE_CHECKS.md').read_text(encoding='utf-8'),
                'Unreported source FPS inconsistency '+source['id'])
        check(math.isclose(row['allocated_device_seconds_proxy'],source['devices']*source['chunk_ms']/1000),'Bad device-time proxy '+source['id'])
    check([r['row_id'] for r in derived['scaling'] if not r['fps_matches_time_with_integer_rounding_allowance']]==['R04_MV_8'],
        'FPS source-discrepancy audit drift')
    audit=derived['worldengine_scope_audit']
    check(audit['status']=='source_scope_ambiguity_excluded_from_cross_system_ranking','Source ambiguity silently accepted')
    check(abs(audit['throughput_if_stage_wall_times_are_summed']-11.59)<0.02,'Serial-time audit incorrect')
    check(abs(audit['throughput_if_all_scenarios_complete_in_parallel_wall_time']-22.606)<0.01,'Parallel-time audit incorrect')
    check(derived['worldengine_posttraining_gpu_hours'] is None,'Assumed post-training device count')
    paper_rows=list(csv.DictReader((ROOT/'catalog/literature.csv').open(encoding='utf-8-sig')))
    n21=next((p for p in paper_rows if p['original_id']=='N21'),None)
    check(n21 is not None and n21['year']=='2021','N21 missing or incorrect volume year')
    if n21:
        check(n21['pdf_availability']=='local_only' and n21['current_coded']=='true','N21 provenance not integrated')
    for p in (ROOT/'ACME').rglob('*.md'):
        t=p.read_text(encoding='utf-8')
        check(not any(ord(c)<32 and c not in '\n\r' for c in t),'Control character in '+str(p.relative_to(ROOT)))
        check(t.count('$$')%2==0,'Unpaired display math in '+p.name)
        for target in re.findall(r'\]\(([^)]+)\)',t):
            target=target.strip('<>').split('#')[0]
            if target and not re.match(r'^[a-z]+:',target):
                check((p.parent/target).exists(),'Broken ACME link '+str(p.relative_to(ROOT))+' -> '+target)
    for r in load('navigation_provenance.json'):
        p=ROOT/r['archive_path']
        check(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],'Lost previous navigation '+r['path'])
    checked=0
    for s in sources:
        if s.get('note_path'):check((ROOT/s['note_path']).is_file(),'Missing source note '+s['id'])
        if local_sources and s.get('local_path'):
            p=ROOT.parent/s['local_path']
            check(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'],'Source hash changed '+s['id'])
            checked+=1
    check('not_new_model_experiments' in derived['type'],'Derived arithmetic mislabeled')
    summary=json.loads((ROOT/'catalog/summary.json').read_text(encoding='utf-8'))
    check(summary['literature_registered']==191,'Library count drift')
    check(summary['new_training_runs']==0 and summary['new_hardware_runs']==0,'Unexpected experiment claim')
    report={'passed':not errors,'resource_rows':len(resources),'interface_cases':len(interfaces),'analysis_claims':len(claims),'local_source_hashes_checked':checked,'errors':errors}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-sources',action='store_true');a=p.parse_args()
    raise SystemExit(0 if verify(a.local_sources) else 1)
