"""Build portable indexes from preserved evidence. No network or experiment runs."""
import argparse
import csv
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def build():
    assets = {r['path']: r for r in read_json('catalog/assets.json')['files']}
    papers = read_csv('EAAI/literature/literature_index.csv')
    updates = read_json('catalog/literature_updates_20261024.json')
    original_ids = {r['id'] for r in papers}
    papers += updates['additions']
    acme = read_json('catalog/acme_extension_20261024.json')
    papers += acme['additions']
    acme_review_ids = set(read_json('ACME/analysis_20261024/coding.json'))
    coding = read_json('research/reading_20261024/coding.json')
    current_sources = {r['id']: r for r in read_json('research/reading_20261024/source_manifest.json')['papers']}
    ledger = {r['id']: r for r in read_csv('research/evidence/evidence_ledger.csv')}
    claims = [json.loads(line) for line in (ROOT / 'EAAI/industry/writing_corpus/claims.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    sources = read_json('EAAI/industry/writing_corpus/source_registry.json')
    new_claims = read_json('EAAI/industry/updates_20261024/claims.json')
    literature = []
    for row in papers:
        key = row['id']
        row = {**row, **updates['overrides'].get(key, {})}
        extraction = f'research/evidence/_md/{key}.md'
        if not (ROOT / extraction).is_file():
            extraction = ''
        pdf = row.get('portable_pdf_path', '')
        note = row.get('evidence_path', row.get('portable_evidence_path', ''))
        identifier = row['identifier']
        arxiv = re.search(r'(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)', identifier, re.I)
        doi = re.search(r'(10\.\d{4,9}/[^\s|]+)', identifier, re.I)
        url = row.get('source_url') or ('https://arxiv.org/abs/' + arxiv[1] if arxiv else ('https://doi.org/' + doi[1] if doi else ''))
        source_hash = current_sources.get(key, {}).get('source_sha256') or row.get('pdf_sha256') or assets.get(pdf, {}).get('sha256', '')
        available = bool(pdf and pdf.lower().endswith('.pdf') and source_hash)
        literature.append({'paper_id': 'paper:' + key, 'original_id': key, 'title': row['title'],
            'category': row['category'], 'year': row['year'], 'authors': row['authors'],
            'venue': row['venue'], 'identifier': identifier, 'source_url': url,
            'inclusion_status': row['inclusion_status'], 'original_verification': row.get('verification', ''),
            'ledger_coded': str(key in ledger).lower(), 'evidence_path': note,
            'extraction_path': extraction, 'pdf_local_path': pdf,
            'pdf_availability': 'local_only' if available else ('html_reviewed' if key == 'N08' else 'missing'),
            'pdf_sha256': source_hash if available else '',
            'verification_scope': row.get('verification_scope', 'Imported assessments; repository integrity check does not constitute new full-text review'),
            'review_status': row.get('review_status', 'inherited_assessment'),
            'reviewed_version': row.get('reviewed_version', 'See inherited source note'),
            'freshly_coded': str(key in coding or key in acme_review_ids).lower(),
            'current_coded': str(key in ledger or key in coding or key in acme_review_ids).lower(),
            'registered_in_snapshot': '2026-10-22' if key in original_ids else '2026-10-24',
            'core_claim_eligible': str(row.get('core_claim_eligible', key in ledger)).lower()})
    claim_rows = [{'claim_id': 'claim:' + c['id'], 'original_id': c['id'], 'entity': c['entity'],
        'topic': c['topic'], 'claim_zh': c['claim_zh'], 'evidence_type': c['evidence_type'],
        'source_ids': json.dumps(c['source_ids'], ensure_ascii=False),
        'source_urls': json.dumps(c['source_urls'], ensure_ascii=False),
        'local_locators': json.dumps(c['local_locators'], ensure_ascii=False),
        'cl_status': c['cl_status'], 'limitation': c['limitation'], 'survey_use': c['survey_use'],
        'checked_date': c.get('checked_date', ''), 'corpus_file': 'EAAI/industry/writing_corpus/' + c['corpus_file']}
        for c in claims]
    for c in new_claims:
        claim_rows.append({'claim_id': 'claim:' + c['id'], 'original_id': c['id'], 'entity': c['entity'],
            'topic': c['topic'], 'claim_zh': c['claim_zh'], 'evidence_type': c['evidence_type'],
            'source_ids': json.dumps(c['source_ids'], ensure_ascii=False),
            'source_urls': json.dumps(c['source_urls'], ensure_ascii=False),
            'local_locators': json.dumps(c['local_locators'], ensure_ascii=False),
            'cl_status': c['cl_status'], 'limitation': c['limitation'], 'survey_use': c['survey_use'],
            'checked_date': c['checked_date'], 'corpus_file': c['corpus_file']})
    summary = {'schema_version': 2, 'release_date': '2026-10-24',
        'target_venue': 'Archives of Computational Methods in Engineering (preparation)',
        'previous_target_venue': 'Engineering Applications of Artificial Intelligence',
        'literature_registered': len(literature), 'literature_ledger_rows': len(ledger),
        'literature_with_evidence_paths': sum(bool(r['evidence_path']) for r in literature),
        'literature_with_extracted_text': sum(bool(r['extraction_path']) for r in literature),
        'literature_pdf_local_only': sum(r['pdf_availability'] == 'local_only' for r in literature),
        'industry_claims': len(claim_rows), 'industry_material_records': len(sources['archived_materials']),
        'industry_check_records_including_overlap': len(sources['current_checks_and_academic_sources']),
        'industry_evidence_snapshot_date': sources['checked_date'],
        'review_count_definition': 'No blanket cover-to-cover claim: 46 targeted source reviews, exact sections in coding.json',
        'targeted_source_reviews_20261024': len(coding),
        'newly_registered_papers_20261024': len(updates['additions']) + len(acme['additions']),
        'acme_additional_literature_reviews': len(acme_review_ids),
        'current_distinct_coded_papers': len(set(ledger) | set(coding) | acme_review_ids),
        'acme_analysis_package': 'ACME/README.md',
        'industry_additional_source_records_20261024': len(read_json('EAAI/industry/updates_20261024/sources.json')['sources']),
        'industry_additional_claims_20261024': len(new_claims),
        'survey_has_original_experiments': False,
        'new_training_runs': 0, 'new_hardware_runs': 0}
    table = ['# 文献与提取语料索引', '', '此页由 `python scripts/build_catalog.py` 生成。登记、编码、文本提取和 PDF 可用性分别计数；原始评审状态不因导入而提升。', '',
        '当前合并索引含新增来源、元数据修订和定向精读；历史表不改写。`当前编码`包括原146行账本、46项阅读包和ACME新增N21的去重并集，不表示所有条目同深度审读。', '',
        '| ID | 题名 | 当前编码 | 证据 | 提取文本 | 原始来源 |', '|---|---|---|---|---|---|']
    for r in literature:
        link = lambda p, label: f'[{label}](../{p})' if p else '未登记'
        source = f'[来源]({r["source_url"]})' if r['source_url'] else '见原始标识'
        table.append(f'| {r["paper_id"]} | {r["title"].replace("|", "/")} | {r["current_coded"]} | {link(r["evidence_path"], "笔记")} | {link(r["extraction_path"], "文本")} | {source} |')
    matrix = []
    for key, c in coding.items():
        row = {'paper_id': key, **c}
        for field in ('limitations', 'locators'):
            row[field] = json.dumps(row[field], ensure_ascii=False)
        matrix.append(row)
    def bib_escape(s):
        return str(s).replace('\\', r'\textbackslash{}').replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')
    bibliography = []
    for r in literature:
        authors = re.sub(r'（[^）]*）|\([^)]*\)', '', r['authors'])
        authors = re.sub(r'\s*[、|；;]\s*', ' and ', authors).strip()
        fields = {'title': r['title'], 'author': authors, 'howpublished': r['venue']}
        year = re.search(r'\b(?:19|20)\d{2}\b', r['year'])
        if year: fields['year'] = year[0]
        if r['source_url']: fields['url'] = r['source_url']
        d = re.search(r'10\.\d{4,9}/[A-Za-z0-9._/()\-]+', r['identifier'])
        if d: fields['doi'] = d[0].rstrip('.')
        fields['note'] = 'Reviewed source: ' + r['reviewed_version'] if r['freshly_coded'] == 'true' else 'Inherited record; confirm cited version before submission'
        body = ',\n'.join('  '+k+' = {'+(v if k in ('url', 'doi') else bib_escape(v))+'}' for k,v in fields.items() if v)
        bibliography.append((r['original_id'], '@misc{'+r['original_id']+',\n'+body+'\n}\n'))
    return {'catalog/literature.csv': csv_text(literature), 'catalog/claims.csv': csv_text(claim_rows),
        'catalog/summary.json': json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        'docs/LITERATURE_INDEX.md': '\n'.join(table) + '\n',
        'research/reading_20261024/evidence_matrix.csv': csv_text(matrix),
        'research/reading_20261024/working_library.bib': '\n'.join(b for _,b in bibliography),
        'research/reading_20261024/reviewed_sources.bib': '\n'.join(b for k,b in bibliography if k in coding)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Fail if checked-in indexes differ; do not write files')
    args = parser.parse_args()
    mismatches = []
    for rel, content in build().items():
        p = ROOT / rel
        if args.check:
            if not p.exists() or p.read_text(encoding='utf-8') != content:
                mismatches.append(rel)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding='utf-8', newline='\n')
    if mismatches:
        raise SystemExit('Stale catalog: ' + ', '.join(mismatches))
    print('Catalog OK' if args.check else 'Catalog rebuilt')


if __name__ == '__main__':
    main()
