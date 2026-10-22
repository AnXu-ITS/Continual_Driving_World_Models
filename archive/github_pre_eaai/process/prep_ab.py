# -*- coding: utf-8 -*-
"""Prepare A+B worklist: canonical metadata + stable ids + extract PDF text to evidence/_text/."""
import openpyxl, json, os, re, fitz

BASE = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey"
EVID = os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "evidence")
TEXTDIR = os.path.join(EVID, "_text")
os.makedirs(TEXTDIR, exist_ok=True)

units = json.load(open(os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "process", "_master_units.json"), encoding="utf-8"))

# arxiv ids for New Recommendation rows (from audit doc) keyed by v2_row
ARXIV_OVERRIDE = {
    101: "2409.14950", 102: "2508.16512", 103: None, 104: "2508.01158", 105: None,
    106: "2512.02417", 107: "2402.16720", 108: "2311.16038", 109: "2504.01941",
    110: "2512.10958", 114: "2210.07729", 115: "2311.17918", 116: "2311.11762",
    117: "2303.04116", 118: "2601.09452", 119: "2607.15898", 120: "2609.03572",
    121: "2602.23259", 122: "2608.11601", 123: "2412.05337",
}
DOI_OVERRIDE = {
    103: "CVPR2024 (openaccess.thecvf.com)",
    105: "10.26599/COMMTR.2026.9640015",
}

def re_arxiv(fn):
    if not fn: return None
    m = re.search(r"(\d{4}\.\d{4,6})", fn.replace("\\", "/").split("/")[-1])
    return m.group(1) if m else None

ab = []
for x in units:
    c = (x["category"] or "").strip()
    if not c or c[0] not in ("A", "B"):
        continue
    r = x["v2_row"]
    arxiv = ARXIV_OVERRIDE.get(r, x["arxiv"]) or re_arxiv(x["filename"])
    doi = DOI_OVERRIDE.get(r, x.get("doi"))
    ab.append(dict(
        v2_row=r, category=c, can_title=x["can_title"], authors=x["authors"],
        year=x["year"], venue=x["venue"], arxiv=arxiv, doi=doi,
        pdf_abs=x["pdf_abs"], audit_notes=x["audit_notes"], reason=x["reason"],
    ))

# sort: A first (by row), then B (by row)
ab.sort(key=lambda d: (0 if d["category"][0] == "A" else 1, d["v2_row"]))

# assign ids
from collections import Counter
cc = Counter()
for d in ab:
    cls = d["category"][0]
    cc[cls] += 1
    d["id"] = f"{cls}{cc[cls]:02d}"

# extract text
for d in ab:
    txt = ""
    if d["pdf_abs"] and os.path.exists(d["pdf_abs"]):
        try:
            doc = fitz.open(d["pdf_abs"])
            for p in doc:
                txt += p.get_text() + "\n"
            d["pages"] = doc.page_count
        except Exception as e:
            d["pages"] = -1
            d["extract_err"] = str(e)
    else:
        d["pages"] = 0
        d["extract_err"] = "missing pdf"
    d["text_chars"] = len(txt.strip())
    with open(os.path.join(TEXTDIR, d["id"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(txt)

out = os.path.join(EVID, "_worklist_ab.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(ab, f, ensure_ascii=False, indent=1)

print("A+B units:", len(ab), "| A:", cc["A"], "B:", cc["B"])
print("text cache:", TEXTDIR)
for d in ab:
    flag = "" if d["pages"] > 0 and d["text_chars"] > 500 else "  <-- SHORT/EMPTY"
    print(f"  {d['id']} | {d['category'][:12]:12} | pages={d['pages']:3} chars={d['text_chars']:7} | arxiv={d['arxiv']} | {d['can_title'][:48]}{flag}")
print("wrote", out)
