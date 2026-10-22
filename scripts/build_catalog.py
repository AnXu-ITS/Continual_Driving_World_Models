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
    ledger = {r['id']: r for r in read_csv('research/evidence/evidence_ledger.csv')}
    claims = [json.loads(line) for line in (ROOT / 'EAAI/industry/writing_corpus/claims.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    sources = read_json('EAAI/industry/writing_corpus/source_registry.json')
    literature = []
    for row in papers:
        key = row['id']
        extraction = f'research/evidence/_md/{key}.md'
        if not (ROOT / extraction).is_file():
            extraction = ''
        pdf = row['portable_pdf_path']
        note = row['portable_evidence_path']
        identifier = row['identifier']
        arxiv = re.search(r'(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)', identifier, re.I)
        doi = re.search(r'(10\.\d{4,9}/[^\s|]+)', identifier, re.I)
        url = 'https://arxiv.org/abs/' + arxiv[1] if arxiv else ('https://doi.org/' + doi[1] if doi else '')
        literature.append({'paper_id': 'paper:' + key, 'original_id': key, 'title': row['title'],
            'category': row['category'], 'year': row['year'], 'authors': row['authors'],
            'venue': row['venue'], 'identifier': identifier, 'source_url': url,
            'inclusion_status': row['inclusion_status'], 'original_verification': row['verification'],
            'ledger_coded': str(key in ledger).lower(), 'evidence_path': note,
            'extraction_path': extraction, 'pdf_local_path': pdf,
            'pdf_availability': 'local_only' if pdf in assets else 'missing',
            'pdf_sha256': assets.get(pdf, {}).get('sha256', ''),
            'verification_scope': 'Imported assessments; repository integrity check does not constitute new full-text review'})
    claim_rows = [{'claim_id': 'claim:' + c['id'], 'original_id': c['id'], 'entity': c['entity'],
        'topic': c['topic'], 'claim_zh': c['claim_zh'], 'evidence_type': c['evidence_type'],
        'source_ids': json.dumps(c['source_ids'], ensure_ascii=False),
        'source_urls': json.dumps(c['source_urls'], ensure_ascii=False),
        'local_locators': json.dumps(c['local_locators'], ensure_ascii=False),
        'cl_status': c['cl_status'], 'limitation': c['limitation'], 'survey_use': c['survey_use'],
        'checked_date': c.get('checked_date', ''), 'corpus_file': 'EAAI/industry/writing_corpus/' + c['corpus_file']}
        for c in claims]
    summary = {'schema_version': 1, 'release_date': '2026-10-22',
        'target_venue': 'Engineering Applications of Artificial Intelligence',
        'literature_registered': len(literature), 'literature_ledger_rows': len(ledger),
        'literature_with_evidence_paths': sum(bool(r['evidence_path']) for r in literature),
        'literature_with_extracted_text': sum(bool(r['extraction_path']) for r in literature),
        'literature_pdf_local_only': sum(r['pdf_availability'] == 'local_only' for r in literature),
        'industry_claims': len(claims), 'industry_material_records': len(sources['archived_materials']),
        'industry_check_records_including_overlap': len(sources['current_checks_and_academic_sources']),
        'industry_evidence_snapshot_date': sources['checked_date'],
        'new_full_text_reviews': 0, 'new_training_runs': 0, 'new_hardware_runs': 0}
    table = ['# 文献与提取语料索引', '', '此页由 `python scripts/build_catalog.py` 生成。登记、编码、文本提取和 PDF 可用性分别计数；原始评审状态不因导入而提升。', '',
        '| ID | 题名 | 编码账本 | 证据 | 提取文本 | 原始来源 |', '|---|---|---|---|---|---|']
    for r in literature:
        link = lambda p, label: f'[{label}](../{p})' if p else '未登记'
        source = f'[来源]({r["source_url"]})' if r['source_url'] else '见原始标识'
        table.append(f'| {r["paper_id"]} | {r["title"].replace("|", "/")} | {r["ledger_coded"]} | {link(r["evidence_path"], "笔记")} | {link(r["extraction_path"], "文本")} | {source} |')
    return {'catalog/literature.csv': csv_text(literature), 'catalog/claims.csv': csv_text(claim_rows),
        'catalog/summary.json': json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        'docs/LITERATURE_INDEX.md': '\n'.join(table) + '\n'}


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
