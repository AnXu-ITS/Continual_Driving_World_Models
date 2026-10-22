# -*- coding: utf-8 -*-
"""Normalize unresolved cross-reference placeholders (Ref:type:label, \ref{}) into
readable abbreviated forms. Idempotent."""
import os, re, json

M = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\evidence\_md"

ABBR = {
    "sec": "Sec.", "section": "Sec.", "Sec": "Sec.", "Section": "Sec.",
    "subsec": "Sec.", "subsection": "Sec.", "sub": "Sec.",
    "app": "App.", "appendix": "App.", "Appendix": "App.",
    "sup": "Supp.", "para": "Para.",
    "eq": "Eq.", "equation": "Eq.", "equ": "Eq.",
    "fig": "Fig.", "figure": "Fig.", "Fig": "Fig.",
    "tab": "Tab.", "table": "Tab.", "Table": "Tab.", "tb": "Tab.",
    "algo": "Alg.", "alg": "Alg.", "algorithm": "Alg.",
    "thm": "Thm.", "lemma": "Lemma", "prop": "Prop.", "cor": "Cor.",
    "def": "Def.", "ass": "Assm.", "assumption": "Assm.", "lab": "Lab.",
}

rx_ref = re.compile(r"Ref:\s*([A-Za-z]+):\s*([A-Za-z0-9_]+)")
rx_lref = re.compile(r"\\ref\{([^}]*)\}")

def norm_ref(m):
    typ, lab = m.group(1), m.group(2).replace("_", " ")
    abbr = ABBR.get(typ, typ.capitalize() + ".")
    return f"{abbr} {lab}"

total = 0
for f in sorted(os.listdir(M)):
    if not f.endswith(".md"):
        continue
    p = os.path.join(M, f)
    t = open(p, encoding="utf-8").read()
    t2, n1 = rx_ref.subn(norm_ref, t)
    t2, n2 = rx_lref.subn(lambda m: "§" + m.group(1).replace("_", " "), t2)
    if t2 != t:
        open(p, "w", encoding="utf-8").write(t2)
        total += n1 + n2

print("normalized cross-references:", total)
