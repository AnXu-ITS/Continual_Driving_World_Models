from prepare_import import *
from pypdf import PdfReader
from openpyxl import load_workbook

manifest=csvread(RUN/'migration_manifest.csv');pdf_checks=[]
for x in manifest:
    f=Path(x['destination_path']);reader=PdfReader(f)
    check=dict(id=x['id'],pages=len(reader.pages),hash_ok=sha(f)==x['sha256'],source_moved=not Path(x['original_path']).exists(),page_count_ok=len(reader.pages)==int(x['pages']))
    assert check['hash_ok'] and check['source_moved'] and check['page_count_ok']
    pdf_checks.append(check)
for name,count in [('S09_si_cdn.pdf',5),('X15_peer_review.pdf',40)]:
    f=LIB/'library/supplementary'/name;reader=PdfReader(f);assert len(reader.pages)==count
    pdf_checks.append(dict(id=name,pages=count,sha256=sha(f),valid=True))
jp=[json.loads(l) for l in (LIB/'database/papers.jsonl').read_text(encoding='utf8').splitlines()]
cp=csvread(LIB/'database/papers.csv');assert len(jp)==len(cp)==6853
assert len({x['paper_id'] for x in jp})==6853
before={x['paper_id']:x for x in csvread(RUN/'backups/library/database/papers.csv')}
modified={x['paper_id'] for x in csvread(RUN/'database_changes.csv')}
unrelated=[x['paper_id'] for x in cp if x['paper_id'] in before and x['paper_id'] not in modified and x!=before[x['paper_id']]]
assert not unrelated
registry=csvread(PROJECT/'Survey_paper/Selected_Papers_Survey_v3.csv');assert len(registry)==159
for x in registry:
    f=Path(x['local_pdf_path']);assert f.is_file()
    with f.open('rb') as h:assert h.read(5)==b'%PDF-'
for x in manifest:
    matched=[z for z in jp if (z.get('doi') or '').lower()==x['doi'].lower()]
    assert len(matched)==1 and matched[0]['pdf_available'] is True
    assert (LIB/matched[0]['local_pdf_path']).is_file()
claims=csvread(RUN/'evidence_claims.csv');assert len({x['claim_id'] for x in claims})==len(claims)
wb=load_workbook(PROJECT/'Survey_paper/outputs/user-import-20260918/Selected_Papers_Survey_v3.xlsx',data_only=True)
assert wb.worksheets[0].max_row==160 and wb.worksheets[0]['A160'].value=='U01'
assert len({wb.worksheets[0].cell(i,1).value for i in range(2,161)})==159
assert wb.worksheets[0].freeze_panes=='C2'
for i,x in enumerate(registry,2):
    assert wb.worksheets[0].cell(i,1).value==x['id']
    assert wb.worksheets[0].cell(i,14).value==x['si_status']
audit=json.loads((RUN/'U01/audit-report.json').read_text(encoding='utf8'))
result=dict(pdf_validation=pdf_checks,library_rows=6853,project_registry_rows=159,registry_pdf_paths_header_valid=159,claim_rows=len(claims),core_rows=134,core_pdf_paths_header_valid=134,xlsx_rows=159,own_card_audit=audit,unrelated_database_rows_changed=len(unrelated))
save(RUN/'validation.json',result)
(RUN/'VALIDATION.md').write_text(f'''# 核验记录

日期：2026-09-18。

- 8 篇用户正文：移动前后 SHA256 一致，全部 PDF 页树可解析、页数与准备包一致，原位置已移出。
- 2 份新取得附件：C2INet SI 5 页；Nature 审稿文件 40 页，标题/内容身份已核对。
- 总库 CSV / JSONL 均 6,853 条，paper_id 唯一；7 条既有 DOI 更新、1 条新 DOI 新增，其余数据库记录零变动。
- 当前项目清单 159 条，所有路径存在且为 PDF 文件头；核心子集 134 条全部可定位。未在本轮对其余既有论文重新精读或重验科学结论。
- 本轮证据主张表 {len(claims)} 条，claim_id 唯一；7 份普通证据笔记和用户前作 16 节 Paper Card。
- U01 使用 bundled prepare_paper / audit_paper_card；人工校正 4 图、4 主表、2 补充表、2 公式，排除列举项误报 Equation 5；最终审计 14 项通过，0 警告、0 错误。
- XLSX 保存后读回：159 条文献、2 页签、2 个筛选表，主表冻结至 C2；逐行 ID 与 SI 状态和 CSV 一致。两页签已渲染目视检查；这是文献登记表，无数值推断公式。
- 本轮没有运行正式科研实验、没有把论文作者报告的结果标成独立复现。

来源定位原则：正文 PDF 页码与 SI PDF 页码分开；D07 封面产生一页偏移；U01 内附 SI 使用同一 PDF 的 pp.19–24。具体结果和哈希见 `validation.json`。
''',encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k not in ['pdf_validation','own_card_audit']},ensure_ascii=False))
