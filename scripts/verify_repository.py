"""Validate imported bytes, catalog references, current navigation and state boundaries."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
from build_catalog import ROOT, build, read_csv, read_json


def verify():
    errors = []
    def require(condition, message):
        if not condition:
            errors.append(message)
    manifest = read_json('catalog/assets.json')['files']
    retired = {r['old_path']: r for r in read_json('catalog/retired_assets_20261024.json')['files']}
    imported = [r for r in manifest if r['availability'] in ('in_repository', 'curated_in_repository')]
    for r in imported:
        path = ROOT / r['path']
        require(path.is_file(), 'Missing imported file: ' + r['path'])
        if path.is_file():
            require(hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256'], 'Changed imported bytes: ' + r['path'])
    legacy = read_json('catalog/legacy_path_map.json')['files']
    for r in legacy:
        saved = retired.get(r['archive_path'], {})
        require(r.get('availability') == 'archived_locally'
                and saved.get('sha256') == r['sha256']
                and saved.get('archive_path') == r.get('archive_workspace_path'),
                'Legacy archive reference mismatch: ' + r['old_path'])
    for r in manifest:
        if r['availability'] == 'archived_locally':
            saved = retired.get(r['path'], {})
            require(saved.get('sha256') == r['sha256']
                    and saved.get('archive_path') == r.get('archive_workspace_path'),
                    'Retired asset reference mismatch: ' + r['path'])
    for rel, text in build().items():
        require((ROOT / rel).read_text(encoding='utf-8') == text, 'Stale generated index: ' + rel)
    papers = read_csv('catalog/literature.csv')
    require(len({r['paper_id'] for r in papers}) == len(papers), 'Duplicate paper IDs')
    for r in papers:
        for key in ('evidence_path', 'extraction_path'):
            require(not r[key] or (ROOT / r[key]).is_file(), 'Unresolved paper path: ' + r['paper_id'] + '/' + key)
    claims = read_csv('catalog/claims.csv')
    summary = read_json('catalog/summary.json')
    require(summary['literature_registered'] == len(papers), 'Literature denominator drift')
    require(summary['industry_claims'] == len(claims), 'Claim denominator drift')
    expected_extractions = sum(bool(r['extraction_path']) for r in papers)
    require(summary['literature_with_extracted_text'] == expected_extractions, 'Extraction denominator drift')
    require(f'{expected_extractions} 份提取文本' in (ROOT / 'README.md').read_text(encoding='utf-8'), 'README extraction count is stale')
    require(len({r['claim_id'] for r in claims}) == len(claims), 'Duplicate claim IDs')
    registry = read_json('EAAI/industry/writing_corpus/source_registry.json')
    source_ids = {r['id'] for group in ('archived_materials', 'current_checks_and_academic_sources') for r in registry[group]}
    source_ids.update(r['id'] for r in read_json('EAAI/industry/updates_20261024/sources.json')['sources'])
    for row in claims:
        for sid in json.loads(row['source_ids']):
            require(sid in source_ids, 'Unresolved claim source: ' + row['claim_id'] + ' -> ' + sid)
        require(bool(row['limitation']), 'Missing claim limit: ' + row['claim_id'])
    status = read_json('catalog/research_status.json')
    states = {r['id']: r for r in status['components']}
    require(status.get('article_scope', {}).get('original_experiments_in_article') is False, 'Current article must remain a pure survey')
    require(states['E4_v1']['status'] == 'NOT_ACCEPTED', 'E4 v1 must retain audit rejection')
    require(states['E5_v2']['status'] == 'NO_GO_FORMAL', 'E5 v2 must retain stop decision')
    require(states['HIL_v1']['status'] == 'PREFORMAL_INCOMPLETE', 'HIL must not be promoted to formal')
    for component in states.values():
        require([r['original_path'] for r in component.get('archived_evidence', [])] == component['evidence_paths'],
                'Historical evidence mapping incomplete: ' + component['id'])
        for ref in component.get('archived_evidence', []):
            saved = retired.get(ref['original_path'], {})
            require(saved.get('sha256') == ref['sha256']
                    and saved.get('archive_path') == ref['archive_workspace_path'],
                    'Missing archived status evidence: ' + ref['original_path'])
    navigation = read_json('catalog/navigation.json')['current_documents']
    link_count = 0
    for rel in navigation:
        path = ROOT / rel
        require(path.is_file(), 'Missing navigation: ' + rel)
        if not path.exists():
            continue
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            target = unquote(target.strip('<>').split('#')[0])
            if not target or re.match(r'^[a-z]+:', target):
                continue
            link_count += 1
            require((path.parent / target).exists(), f'Broken current link: {rel} -> {target}')
    report = {'scope': 'Repository integrity and current navigation; no training, hardware or external source re-review',
        'imported_files_checked': len(imported), 'legacy_archive_references_checked': len(legacy),
        'local_archive_bytes_checked': False,
        'papers': len(papers), 'claims': len(claims), 'current_local_links_checked': link_count,
        'errors': errors, 'passed': not errors}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    raise SystemExit(0 if verify()['passed'] else 1)
