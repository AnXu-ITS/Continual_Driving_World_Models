"""Verify the read-only guard rails before declaring the objective complete.

Confirms:
  * reference/charter_v1 still matches its own manifest hashes (E1/E2 source untouched)
  * the original input documents still match the hashes recorded in handoff appendix A.1
  * writing is disabled in both workflow control and both extension states
  * neither extension records a protocol freeze or a formal matrix run
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BASE = Path(r"C:\Users\Sti\Desktop\E34")
EXT = BASE / "continual_driving_extensions" / "extensions"
REF = BASE / "continual_driving_extensions" / "reference" / "charter_v1"

DOC_HASHES = {
    "E3_Argoverse2_Continual_Prediction_Protocol.md":
        "fe725ba08e273880b293f691503103e78667a7db7944e0de358c03551db02b33",
    "E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md":
        "6abd38272be857d3b283c0504f2024822d78b4fc77f0896b85fccd1d0631213e",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ok = True

    print("=== E1/E2 reference tree is untouched ===")
    man_path = REF / "REFERENCE_MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    bad = []
    for name, expected in man["files"].items():
        p = REF / name
        if not p.exists():
            bad.append(f"{name}: MISSING")
        elif sha(p) != expected:
            bad.append(f"{name}: HASH MISMATCH")
    print(f"  files checked: {len(man['files'])}")
    if bad:
        ok = False
        print("  PROBLEMS:")
        for b in bad:
            print("   ", b)
    else:
        print("  OK all reference files match their manifest hashes")

    print()
    print("=== original input documents unchanged ===")
    for name, expected in DOC_HASHES.items():
        p = BASE / name
        got = sha(p) if p.exists() else "MISSING"
        good = got == expected
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name}")
        if not good:
            print(f"        expected {expected}")
            print(f"        got      {got}")

    print()
    print("=== writing remains disabled ===")
    wc = json.loads((BASE / "continual_driving_extensions" / ".research" /
                     "WORKFLOW_CONTROL.json").read_text(encoding="utf-8"))
    for k in ("writing_authorized", "manuscript_export_enabled"):
        good = wc[k] is False
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} WORKFLOW_CONTROL.{k} = {wc[k]}")
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        st = json.loads((EXT / name / ".research" / "STATE.json").read_text(encoding="utf-8"))
        good = st.get("writing_authorized") is False
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name}.STATE.writing_authorized = "
              f"{st.get('writing_authorized')}")

    print()
    print("=== no freeze, no formal matrix ===")
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        st = json.loads((EXT / name / ".research" / "STATE.json").read_text(encoding="utf-8"))
        frozen = st.get("protocol_frozen", False)
        ran = st.get("formal_matrix_run", False)
        design = st.get("design_status", "")
        good = (frozen is False) and (ran is False)
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name}: protocol_frozen={frozen} "
              f"formal_matrix_run={ran} design_status={design or 'n/a'}")

    print()
    print("VERDICT:", "ALL GUARD RAILS INTACT" if ok else "GUARD RAIL VIOLATION")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
