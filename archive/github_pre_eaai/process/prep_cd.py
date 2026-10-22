# -*- coding: utf-8 -*-
"""Prepare C+D worklist: dedup, canonical metadata, ids, extract PDF text."""
import json, os, re, fitz

BASE = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey"
EVID = os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "evidence")
TEXTDIR = os.path.join(EVID, "_text")
os.makedirs(TEXTDIR, exist_ok=True)

units = json.load(open(os.path.join(BASE, "TIV_Continual_Driving_World_Models_survey", "process", "_master_units.json"), encoding="utf-8"))

DROP_ROWS = {19, 33}  # known duplicate research units (same arXiv as rows 18/32)

ARXIV_OVERRIDE = {
    111: "2603.09086",   # Latent WM taxonomy (ADD-12)
    126: "2606.32026",   # AdaJEPA
    127: "2601.22647",   # TMoW
    128: "2602.02799",   # AgentOWL
    129: "2607.19749",   # Dream Rehearsal
    130: "2210.03482",   # CLAD
    131: "2403.02622",   # Initial Survey
    132: "2501.11260",   # Survey of WM
    133: "2502.10498",   # Role of WM
    134: "2607.08072",   # Post-Training
}
DOI_OVERRIDE = {
    135: "10.36227/techrxiv.176523308.84756413/v1",  # Robustness Review (TechRxiv)
    137: "10.1016/j.knosys.2022.110022",             # CLTP-MAN
}

def re_arxiv(fn):
    if not fn: return None
    m = re.search(r"(\d{4}\.\d{4,6})", fn.replace("\\", "/").split("/")[-1])
    return m.group(1) if m else None

cd = []
for x in units:
    c = (x["category"] or "").strip()
    if not c or c[0] not in ("C", "D"):
        continue
    if x["v2_row"] in DROP_ROWS:
        continue
    r = x["v2_row"]
    arxiv = ARXIV_OVERRIDE.get(r, x["arxiv"]) or re_arxiv(x["filename"])
    doi = DOI_OVERRIDE.get(r, x.get("doi"))
    cd.append(dict(
        v2_row=r, category=c, can_title=x["can_title"], authors=x["authors"],
        year=x["year"], venue=x["venue"], arxiv=arxiv, doi=doi,
        pdf_abs=x["pdf_abs"], audit_notes=x["audit_notes"], reason=x["reason"],
    ))

# sort D first (small, easier to read order), then C; within class by row
cd.sort(key=lambda d: (0 if d["category"][0] == "D" else 1, d["v2_row"]))

from collections import Counter
cc = Counter()
for d in cd:
    cls = d["category"][0]
    cc[cls] += 1
    d["id"] = f"{cls}{cc[cls]:02d}"

for d in cd:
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

out = os.path.join(EVID, "_worklist_cd.json")
json.dump(cd, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("C+D units:", len(cd), "| D:", cc["D"], "C:", cc["C"])
for d in cd:
    flag = "" if d["pages"] > 0 and d["text_chars"] > 500 else "  <-- SHORT/EMPTY"
    print(f"  {d['id']} | {d['category'][:10]:10} | p={d['pages']:3} c={d['text_chars']:7} | {d['can_title'][:52]}{flag}")
print("wrote", out)
