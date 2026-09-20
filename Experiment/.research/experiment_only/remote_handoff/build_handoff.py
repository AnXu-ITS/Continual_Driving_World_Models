from pathlib import Path
import base64
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
PROJECT = EXP.parent
DOWNLOADS = Path.home() / 'Downloads'
NAME = 'E3_E4_Test_Machine_Engineering_Handoff.md'

def sha(data):
    return hashlib.sha256(data).hexdigest()

gate = json.loads((EXP / 'readiness.json').read_text(encoding='utf-8-sig'))
for name, expected in gate['source_files'].items():
    assert sha((EXP / name).read_bytes()) == expected, name
protection = json.loads((EXP / '.research/experiment_only/manuscript_protection.json').read_text(encoding='utf-8-sig'))
for name, expected in protection['files'].items():
    assert sha((PROJECT / name).read_bytes()) == expected, name
assert not any((PROJECT / p).exists() for p in protection['absent_paths'])

protocol_names = ['E3_Argoverse2_Continual_Prediction_Protocol.md', 'E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md']
protocols = {name: sha((DOWNLOADS / name).read_bytes()) for name in protocol_names}
expected_protocols = {
    protocol_names[0]: 'fe725ba08e273880b293f691503103e78667a7db7944e0de358c03551db02b33',
    protocol_names[1]: '6abd38272be857d3b283c0504f2024822d78b4fc77f0896b85fccd1d0631213e',
}
assert protocols == expected_protocols, 'Uploaded protocol versions changed; review before packaging'

selected = sorted(name for name in gate['source_files'] if name.startswith(('src/', 'config/sumo/')))
files = {name: (EXP / name).read_bytes() for name in selected}
for name in ['config/charter_v1/E1_61001.json', 'config/charter_v1/analysis_spec.json', 'requirements.txt']:
    files[name] = (EXP / name).read_bytes()
spec = json.loads(files['config/charter_v1/analysis_spec.json'])
canonical_spec = json.dumps(spec, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf-8')
assert sha(canonical_spec) == gate['analysis_spec_hash']
e1_config = json.loads(files['config/charter_v1/E1_61001.json'])
assert sha(json.dumps(e1_config, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf-8')) == spec['units'][0]['protocol_hash']
files['REFERENCE_README.md'] = '''# Reference assets only

Source: accepted charter_v1 project, E1/E2 completed. This subset is not the
complete old archive and is not an E3/E4 implementation. The manifest records
the original source-set hash for provenance; use individual file hashes to
verify the subset. src and SUMO assets match the readiness source_files ledger.
One E1 config and its analysis spec supply concrete reference values only.
requirements.txt is a historical dependency hint, not a lockfile.

Do not run the old pipeline or reuse its manuscript outputs. Review and copy
selected environment, planner, data and audit components into the new extension.
Old defaults, tests and feasibility evidence do not certify new E4 mechanisms.
No data, weights, credentials, manuscript or historical result rows are included.
'''.encode('utf-8')
manifest = {
    'reference_only': True,
    'source_set_hash': gate['source_hash'],
    'protocol_input_sha256': protocols,
    'files': {name: sha(data) for name, data in sorted(files.items())},
    'verification': 'Every selected src/config/sumo file matched original readiness.json before packaging',
}
files['REFERENCE_MANIFEST.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
bio = io.BytesIO()
with zipfile.ZipFile(bio, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for name, data in sorted(files.items()):
        info = zipfile.ZipInfo(name, (2026, 9, 20, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        archive.writestr(info, data)
payload = bio.getvalue()
digest = sha(payload)

extractor = '''from pathlib import Path, PurePosixPath
import base64, hashlib, io, json, re, sys, zipfile

doc = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
if dest.exists():
    raise SystemExit("Destination already exists: use a new empty path; nothing overwritten")
body = doc.read_text(encoding="utf-8-sig")
pattern = r"<!-- BEGIN_REFERENCE_ZIP_BASE64 -->\\s*```text\\s*([A-Za-z0-9+/=\\s]+?)\\s*```\\s*<!-- END_REFERENCE_ZIP_BASE64 -->"
matches = re.findall(pattern, body)
if len(matches) != 1:
    raise SystemExit("Missing/duplicated archive block; obtain the complete original document")
payload = base64.b64decode("".join(matches[0].split()), validate=True)
expected = "__DIGEST__"
if hashlib.sha256(payload).hexdigest() != expected:
    raise SystemExit("Archive SHA256 mismatch")
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    names = z.namelist()
    if len(names) != len(set(names)):
        raise SystemExit("Duplicate archive paths")
    for name in names:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\\\" in name or ":" in name:
            raise SystemExit("Unsafe archive path")
        if not (dest / name).resolve().is_relative_to(dest):
            raise SystemExit("Path escapes destination")
        if (z.getinfo(name).external_attr >> 16) & 0o170000 == 0o120000:
            raise SystemExit("Symlink not allowed")
    manifest = json.loads(z.read("REFERENCE_MANIFEST.json"))
    if set(names) != set(manifest["files"]) | {"REFERENCE_MANIFEST.json"}:
        raise SystemExit("Manifest membership mismatch")
    for name, expected_file in manifest["files"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != expected_file:
            raise SystemExit("File SHA256 mismatch: " + name)
    dest.mkdir(parents=True, exist_ok=False)
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(z.read(name))
print("PASS: extracted and verified", len(names), "reference files to", dest)
'''.replace('__DIGEST__', digest)

lines = ['\n### A.1 输入与参考包哈希\n']
for name, value in protocols.items():
    lines.append(f'- `{name}`：`{value}`。')
lines += [f'- ZIP SHA256：`{digest}`。', f'- ZIP 大小：{len(payload):,} bytes；包内 {len(files)} 个文件（含清单）。',
          f'- 来源完整 source-set hash：`{gate["source_hash"]}`。这是来源索引，不是当前子包的 ZIP hash。',
          '\n### A.2 解包方法\n',
          '把下面 Python 代码保存为 `extract_reference.py`，在三个附件所在目录执行（用目标机真实 Python 可执行文件替换 `python`）：\n',
          '```bash\npython extract_reference.py E3_E4_Test_Machine_Engineering_Handoff.md reference/charter_v1\n```\n',
          '脚本只向全新目标目录写入核验过的文件，不安装依赖、不导入参考包、不启动实验。随后核对两份协议原文件的 SHA256 是否与 A.1 一致；若不同，先比较版本差异而非混用。\n',
          '```python\n' + extractor + '```\n',
          '### A.3 文件清单\n',
          '| 文件 | SHA256 |\n|---|---|']
for name, data in sorted(files.items()):
    lines.append(f'| `{name}` | `{sha(data)}` |')
lines += ['\n## 附录 B：内嵌参考源码（由脚本读取，无需人工阅读）\n',
          '<!-- BEGIN_REFERENCE_ZIP_BASE64 -->\n```text\n' + '\n'.join(textwrap.wrap(base64.b64encode(payload).decode('ascii'), 100)) + '\n```\n<!-- END_REFERENCE_ZIP_BASE64 -->\n',
          '文档结束。本文件仅交接源码和设计；目标机应按正文先验证再开发，不把参考资产视为 E3/E4 的完成证明。\n']
doc = (HERE / 'HANDOFF_BODY.md').read_text(encoding='utf-8') + '\n'.join(lines)
target = HERE / NAME
target.write_text(doc, encoding='utf-8')
download_target = DOWNLOADS / NAME
if download_target.exists() and download_target.read_bytes() != target.read_bytes():
    raise RuntimeError('Downloads handoff already exists with different content; preserve it')
download_target.write_bytes(target.read_bytes())

with tempfile.TemporaryDirectory(prefix='e3_e4_handoff_validation_') as tmp:
    tmp = Path(tmp)
    script = tmp / 'extract_reference.py'
    script.write_text(extractor, encoding='utf-8')
    dest = tmp / 'reference'
    result = subprocess.run([sys.executable, '-B', str(script), str(target), str(dest)], capture_output=True, text=True, check=True)
    for name, data in files.items():
        assert (dest / name).read_bytes() == data, name
    retry = subprocess.run([sys.executable, '-B', str(script), str(target), str(dest)], capture_output=True, text=True)
    assert retry.returncode != 0 and 'already exists' in (retry.stdout + retry.stderr)
    bad_doc = tmp / 'bad.md'
    bad_doc.write_text(doc.replace('<!-- END_REFERENCE_ZIP_BASE64 -->', '<!-- TRUNCATED -->'), encoding='utf-8')
    bad = subprocess.run([sys.executable, '-B', str(script), str(bad_doc), str(tmp / 'invalid')], capture_output=True, text=True)
    assert bad.returncode != 0 and not (tmp / 'invalid').exists()

validation = {
    'checked_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'PASS', 'document': NAME, 'document_sha256': sha(target.read_bytes()),
    'archive_sha256': digest, 'archive_bytes': len(payload), 'archive_files': len(files),
    'protocol_hashes': protocols,
    'checks': {'embedded_extractor_runs': True, 'roundtrip_bytes_equal': True,
               'existing_destination_rejected': True, 'truncated_document_rejected': True,
               'downloads_copy_identical': target.read_bytes() == download_target.read_bytes(),
               'all_54_frozen_files_unchanged': True, 'all_11_protected_files_unchanged': True},
    'no_experiments_started': True,
}
(HERE / 'HANDOFF_VALIDATION.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(validation, ensure_ascii=False))
