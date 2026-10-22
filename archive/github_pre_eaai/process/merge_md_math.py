# -*- coding: utf-8 -*-
"""Merge vertically-fragmented display/inline math (token-per-line + blank separators)
back into single lines. Conservative: requires >=3 math tokens, at least one blank
separator, no LaTeX markup. Idempotent."""
import os, re, json

M = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\evidence\_md"

MATH = re.compile(r"[=+\-−()\[\]{}λΣ∑∫√⊤⊥∈‖φθπσµ×·⋯…∞≈≤≥≠^/|~]")
LATEX = re.compile(r"[\\$&]|text\{|begin\{|end\{")

def is_tok(s):
    return 0 < len(s) <= 50 and not LATEX.search(s) and bool(MATH.search(s))

def merge_text(text):
    lines = text.split("\n")
    out = []
    i, n = 0, len(lines)
    while i < n:
        if is_tok(lines[i].strip()):
            buf = [lines[i].strip()]
            j = i + 1
            blank = 0
            had_blank = False
            while j < n:
                s = lines[j].strip()
                if s == "":
                    blank += 1
                    if blank >= 2:
                        break
                    j += 1
                    continue
                if is_tok(s):
                    buf.append(s)
                    if blank > 0:
                        had_blank = True
                    blank = 0
                    j += 1
                else:
                    break
            if len(buf) >= 3 and had_blank:
                out.append(" ".join(buf))
                i = j
                continue
            out.append(lines[i])
            i += 1
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)

report = {}
for f in sorted(os.listdir(M)):
    if not f.endswith(".md"):
        continue
    p = os.path.join(M, f)
    t = open(p, encoding="utf-8").read()
    t2 = merge_text(t)
    if t2 != t:
        open(p, "w", encoding="utf-8").write(t2)
        report[f] = {"lines_before": t.count("\n"), "lines_after": t2.count("\n")}

json.dump(report, open(r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\process\_md_merge_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("files merged:", len(report))
print("total line reduction:", sum(v["lines_before"] - v["lines_after"] for v in report.values()))
