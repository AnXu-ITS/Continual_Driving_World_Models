# -*- coding: utf-8 -*-
"""Resolve Selected_Papers_Survey_v2.xlsx into unique research units with metadata + local PDF path."""
import openpyxl, json, os, re, unicodedata

BASE = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey"
V2 = os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "Selected_Papers_Survey_v2.xlsx")
META = os.path.join(BASE, "library", "library", "metadata", "downloaded_papers.xlsx")
PDFDIR = os.path.join(BASE, "library", "library", "pdf")

def norm_title(t):
    if not t: return ""
    t = t.lower()
    t = unicodedata.normalize("NFKD", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def basename(p):
    if not p: return ""
    return p.replace("\\", "/").split("/")[-1]

# --- load metadata ---
wb = openpyxl.load_workbook(META, data_only=True)
ws = wb["Sheet1"]
meta_by_basename = {}
meta_by_title = {}
meta_rows = []
for r in ws.iter_rows(min_row=2, values_only=True):
    title, year, authors, doi, kw, score, arx, venue, pub, cit, path, abstract = (list(r) + [None]*12)[:12]
    rec = dict(title=title, year=year, authors=authors, doi=doi, arxiv=arx, venue=venue,
               publisher=pub, citations=cit, path=path, abstract=abstract)
    meta_rows.append(rec)
    b = basename(path)
    if b:
        meta_by_basename.setdefault(b, rec)
    if title and not str(title).startswith("[Orphan"):
        meta_by_title.setdefault(norm_title(title), rec)

# --- load v2 ---
wb2 = openpyxl.load_workbook(V2, data_only=True)
ws2 = wb2["Sheet1"]
v2rows = list(ws2.iter_rows(values_only=True))
header, v2data = v2rows[0], v2rows[1:]

# known duplicate merges (by canonical arxiv id) -> merge into one unit, keep canonical row
DUP_MERGE = {
    "2211.15944": "Kessler-Effectiveness",  # rows 18/19 -> The Effectiveness of World Models for Continual RL
    "2303.08690": "Rahimi-ReplayLocalForgetting",  # rows 32/33
}

units = []
seen_arxiv = set()

def find_meta(fn, title):
    rec = None
    if fn and fn != "In local library":
        b = basename(fn)
        if b in meta_by_basename:
            rec = meta_by_basename[b]
    if rec is None and title:
        rec = meta_by_title.get(norm_title(title))
    return rec

for i, row in enumerate(v2data, start=2):
    filename, title, category, reason, action, notes = (list(row) + [None]*6)[:6]
    rec = find_meta(filename, title)
    # canonical metadata
    can_title = None
    if rec and rec.get("title") and not str(rec["title"]).startswith("[Orphan"):
        can_title = rec["title"]
    else:
        can_title = title if title and title != filename and title != "In local library" else None

    arxiv = (rec or {}).get("arxiv") or ""
    # detect arxiv id from filename
    if not arxiv and filename and filename != "In local library":
        m = re.search(r"(\d{4}\.\d{4,5})", filename)
        if m: arxiv = m.group(1)

    # local pdf resolution
    pdf_abs = None
    b = basename(filename) if filename and filename != "In local library" else None
    if rec and rec.get("path"):
        cand = os.path.join(BASE, "library", "library", "pdf", basename(rec["path"]))
        if os.path.exists(cand): pdf_abs = cand
    if pdf_abs is None and b:
        cand = os.path.join(PDFDIR, b)
        if os.path.exists(cand): pdf_abs = cand
    # title-based search in pdfdir
    if pdf_abs is None and can_title:
        nt = norm_title(can_title)
        for f in os.listdir(PDFDIR):
            if f.lower().endswith(".pdf") and norm_title(f[:40])[:20] == nt[:20]:
                pdf_abs = os.path.join(PDFDIR, f); break

    units.append(dict(
        v2_row=i,
        filename=filename,
        v2_title=title,
        category=category,
        reason=reason,
        audit_action=action,
        audit_notes=notes,
        can_title=can_title,
        authors=(rec or {}).get("authors"),
        year=(rec or {}).get("year"),
        venue=(rec or {}).get("venue"),
        arxiv=arxiv,
        doi=(rec or {}).get("doi"),
        pdf_abs=pdf_abs,
        abstract=(rec or {}).get("abstract"),
    ))

# --- summarize ---
from collections import Counter
print("TOTAL v2 data rows:", len(units))
cat = Counter((u["category"] or "?")[0] if u["category"] else "?" for u in units)
print("Category first-letter counts:", dict(cat))
print("Rows missing canonical title:", sum(1 for u in units if not u["can_title"]))
print("Rows missing PDF:", sum(1 for u in units if not u["pdf_abs"]))
print("Rows missing arxiv:", sum(1 for u in units if not u["arxiv"]))
print()
for u in units:
    if not u["pdf_abs"] or not u["can_title"]:
        print("  [RESOLVE?]", u["v2_row"], "| fn=", u["filename"], "| title=", (u["can_title"] or u["v2_title"])[:60], "| pdf=", bool(u["pdf_abs"]))

out = os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "process", "_master_units.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(units, f, ensure_ascii=False, indent=1)
print("\nWrote", out)
