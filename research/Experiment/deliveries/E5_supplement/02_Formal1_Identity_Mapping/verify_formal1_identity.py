#!/usr/bin/env python3
"""
Verify the E5 formal-1 identity from the delivered artefacts alone.

Reads the 69 cell JSONs out of the MAIN package and checks:
  * every cell records protocol == "formal-1";
  * every cell records the same base_sha256_prefix;
  * that prefix matches the shared base checkpoint shipped in the main package;
  * the two shared audit panels match their recorded hashes.

Run from the supplement root, with the main package extracted alongside it:
    python 02_Formal1_Identity_Mapping/verify_formal1_identity.py [path-to-main-package]
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.abspath(os.path.join(HERE, ".."))
EXPECTED_PROTOCOL = "formal-1"
EXPECTED_PREFIX = "96cc03d6a8979db4"
PANELS = {
    "audit_panel.npz": "afa9d79862100ec559b4cc2ac2e7db3cd1ebdaa5d1822d92c60cf7dc562f046d",
    "audit_panel_S.npz": "a555f767e3bb51a57d8e1cead204c878b4fa3c5c5b79ddfb809d4f9d568780be",
}


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def find_main():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for cand in (os.path.join(os.path.dirname(SUPP),
                              "E5_Continual_WM_Research_Paper_Package"),
                 os.path.join(SUPP, "E5_Continual_WM_Research_Paper_Package")):
        if os.path.isdir(cand):
            return cand
    return None


def main():
    main_pkg = find_main()
    print("=" * 74)
    print("E5 formal-1 identity verification")
    print("=" * 74)
    if not main_pkg or not os.path.isdir(main_pkg):
        print("Could not locate the main package. Pass its path as an argument.")
        return 2
    print(f"main package: {main_pkg}\n")

    cell_dir = os.path.join(main_pkg, "02_E5_v1_Formal_Results", "Bundle_Level_Data")
    cells = sorted(f for f in os.listdir(cell_dir)
                   if re.match(r"formal1_[FEP]_bundle\d+\.json$", f))
    print(f"[1] cell JSONs found: {len(cells)}")
    if len(cells) != 69:
        print(f"    WARNING: expected 69")

    protos, prefixes, missing = set(), set(), []
    for fn in cells:
        with open(os.path.join(cell_dir, fn), encoding="utf-8") as f:
            d = json.load(f)
        if "protocol" not in d or "base_sha256_prefix" not in d:
            missing.append(fn)
        protos.add(d.get("protocol"))
        prefixes.add(d.get("base_sha256_prefix"))

    print(f"[2] distinct protocol values      : {sorted(protos)}")
    print(f"    all equal '{EXPECTED_PROTOCOL}'    : {protos == {EXPECTED_PROTOCOL}}")
    print(f"[3] distinct base prefixes        : {sorted(prefixes)}")
    print(f"    all equal '{EXPECTED_PREFIX}' : {prefixes == {EXPECTED_PREFIX}}")
    print(f"[4] cells missing identity fields : {len(missing)}")

    base = os.path.join(main_pkg, "02_E5_v1_Formal_Results", "Raw_Metrics",
                        "bundles", "bundle0", "wm_base.pt")
    ok_base = os.path.exists(base)
    got = sha256(base)[:16] if ok_base else None
    print(f"[5] shared base checkpoint present: {ok_base}")
    print(f"    sha256 prefix                  : {got}")
    print(f"    matches the recorded prefix    : {got == EXPECTED_PREFIX}")

    print(f"[6] shared audit panels")
    ok_panels = True
    for name, want in PANELS.items():
        p = os.path.join(os.path.dirname(base), name)
        if not os.path.exists(p):
            print(f"    [MISSING] {name}")
            ok_panels = False
            continue
        g = sha256(p)
        ok = g == want
        ok_panels &= ok
        print(f"    [{'OK ' if ok else 'BAD'}] {name}  {g[:16]}")

    verdict = (protos == {EXPECTED_PROTOCOL} and prefixes == {EXPECTED_PREFIX}
               and not missing and got == EXPECTED_PREFIX and ok_panels)
    print(f"\nVERDICT: {'PASS - formal-1 identity verified from the artefacts' if verdict else 'FAIL'}")
    if verdict:
        print("Every cell self-reports formal-1 and the same base prefix, and that prefix")
        print("matches the shipped checkpoint. No pre-freeze manifest is required for this.")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
