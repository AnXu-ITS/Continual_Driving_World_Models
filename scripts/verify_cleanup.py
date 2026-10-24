"""Check the survey-only tree and archive references; optionally hash local archives."""
import argparse
import hashlib
import json
from pathlib import Path
from build_catalog import ROOT, read_json


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def verify(local_archive=False):
    errors = []
    def check(ok, message):
        if not ok:
            errors.append(message)
    cleanup = read_json('catalog/cleanup_20261024.json')
    retired = read_json('catalog/retired_assets_20261024.json')
    files = retired['files']
    check(len({r['old_path'] for r in files}) == len(files), 'Duplicate retired paths')
    check(len(files) == cleanup['retired_file_count'], 'Retired-file count mismatch')
    check(sum(r['bytes'] for r in files) == cleanup['retired_bytes'], 'Retired-byte count mismatch')
    check(retired['baseline_commit'] == cleanup['baseline_commit'], 'Archive baseline mismatch')
    checked = 0
    for row in files:
        check(not (ROOT / row['old_path']).exists(), 'Retired file reintroduced: ' + row['old_path'])
        check(len(row['sha256']) == 64 and row['bytes'] >= 0, 'Invalid archive identity: ' + row['old_path'])
        p = (ROOT.parent / row['archive_path']).resolve()
        archive_root = (ROOT.parent / 'archive/retired_experiments_20261024').resolve()
        check(archive_root in p.parents, 'Archive path escapes expected root: ' + row['old_path'])
        if local_archive:
            check(p.is_file() and p.stat().st_size == row['bytes'] and digest(p) == row['sha256'],
                  'Archived bytes changed: ' + row['old_path'])
            checked += 1
    for row in cleanup['navigation_snapshots']:
        p = ROOT / row['archive_path']
        check(p.is_file() and digest(p) == row['sha256'], 'Lost prior navigation: ' + row['path'])
    workflow = (ROOT / '.github/workflows/validate.yml').read_text(encoding='utf-8')
    for stale in ['recompute_e12_summary', 'test_e4_acceptance', 'hil_v1/tests']:
        check(stale not in workflow, 'Current CI still runs retired experiments: ' + stale)
    summary = read_json('catalog/summary.json')
    for key, value in [('literature_registered',191),('literature_with_extracted_text',170),
                       ('literature_pdf_local_only',189),('industry_claims',114)]:
        check(summary[key] == value, 'Cleanup changed source count: ' + key)
    check(summary['survey_has_original_experiments'] is False, 'Article scope drift')
    if local_archive:
        for row in read_json('catalog/assets.json')['files']:
            if row.get('current_local_path'):
                check((ROOT.parent / row['current_local_path']).exists(),
                      'Unresolved current local asset path: ' + row['path'])
        for row in read_json('catalog/source_packages.json'):
            p = ROOT.parent / row['current_local_path']
            check(p.is_file() and digest(p) == row['sha256'], 'Source package changed: ' + row['source'])
        p = ROOT.parent / retired['snapshot_zip']
        check(p.is_file() and digest(p) == retired['snapshot_sha256'], 'Git snapshot hash mismatch')
        p = ROOT.parent / cleanup['retained_run_zip']
        check(p.is_file() and digest(p) == cleanup['retained_run_zip_sha256'], 'Run archive hash mismatch')
    report = {'passed':not errors, 'retired_references_checked':len(files),
              'navigation_snapshots_checked':len(cleanup['navigation_snapshots']),
              'local_archived_files_hashed':checked,
              'local_snapshot_and_run_zip_hashed':local_archive, 'errors':errors}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return not errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-archive', action='store_true')
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.local_archive) else 1)
