# -*- coding: utf-8 -*-
"""Fix _md files: map mis-extracted control chars back to delimiters, normalize
ligatures, mark the B25 figure-garbled block, scrub C84 IP. Idempotent."""
import os, re, json

M = r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\evidence\_md"

# control char -> delimiter mapping (verified by context sampling)
DELIM = {
    0x00: "(", 0x01: ")",
    0x02: "[", 0x03: "]",
    0x08: "{",
    0x10: "(", 0x11: ")",
    0x12: "(", 0x13: ")",
    0x14: "[", 0x15: "]",
    0x16: "(", 0x17: ")",
    0x1A: "{", 0x1B: "}",
    0x0C: "\n",   # form feed -> page break
    0x0B: "\n",   # vertical tab -> page break
}
# rare codes = table/figure garbling (only meaningful in B25)
RARE = {0x04, 0x05, 0x06, 0x07, 0x0E, 0x0F, 0x18, 0x19, 0x1C, 0x1D, 0x1E, 0x1F}

LIG = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}

def fix_text(t):
    out = []
    for ch in t:
        o = ord(ch)
        if o in DELIM:
            out.append(DELIM[o])
        elif o in RARE:
            out.append(" ")   # rare/table char -> space (keeps structure)
        else:
            out.append(ch)
    s = "".join(out)
    for k, v in LIG.items():
        s = s.replace(k, v)
    return s

report = {}
for f in sorted(os.listdir(M)):
    if not f.endswith(".md"):
        continue
    p = os.path.join(M, f)
    t = open(p, encoding="utf-8").read()
    orig = t
    n_ctrl = sum(1 for ch in t if ord(ch) < 0x20 and ch not in "\t\n\r")

    # 1) B25 figure-garbled block -> placeholder (before generic mapping)
    if f == "B25.md":
        lines = t.split("\n")
        # locate isolated "6" figure-number line then block up to "Figure 6." caption
        start = end = None
        for i, ln in enumerate(lines):
            if ln.strip() == "6" and start is None:
                start = i
            if ln.startswith("Figure 6."):
                end = i
                break
        if start is not None and end is not None and end > start:
            note = "> ⚠️ [Figure 6 柱状图内容在 PDF 抽取中损坏（原始数据化为控制字符）；图题见下方。完整图请回查原始 PDF。]"
            lines[start:end] = [note]
            t = "\n".join(lines)

    # 2) generic delimiter + ligature fix
    t = fix_text(t)

    # 3) C84 IP scrub
    if f == "C84.md":
        t = re.sub(r"\d{1,3}(?:\.\d{1,3}){3}", "[redacted-IP]", t)

    open(p, "w", encoding="utf-8").write(t)
    report[f] = {"ctrl_chars": n_ctrl, "changed": t != orig, "len_before": len(orig), "len_after": len(t)}

json.dump(report, open(r"C:\Users\xuan1\OneDrive\桌面\PhD论文\continual world model survey\TIV_Continual_Driving_World_Models_survey\process\_md_fix_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
changed = {k: v for k, v in report.items() if v["changed"]}
total_ctrl = sum(v["ctrl_chars"] for v in report.values())
print("files with control chars fixed:", len(changed), "| total ctrl chars handled:", total_ctrl)
print("files changed:", len(changed), "of", len(report))
