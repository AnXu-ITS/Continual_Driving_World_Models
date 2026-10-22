#!/usr/bin/env python3
"""
E5 : verify the structural audit's own findings against ground truth.

Two of the audit's verdicts are surprising and must not be trusted on the strength
of the audit script alone:

  Audit 5 FAIL - "a different episode_seed gives a different grid" was False. That
    would mean the initial-state grid is nearly invariant to the seed, which would
    break the section 8 requirement for fresh draws and undermine the paired design.
    But the ORIGINAL pilot ran under that same code and DID show per-bundle
    variation, so the audit may be measuring its own comparison incorrectly.

  Audit 1 FAIL - it demanded that ALL five style fields differ. section 8 requires
    only that the shift is confined to neighbour interaction response, so unchanged
    fields are expected, not a failure. Likely an over-strict audit.

This re-checks both directly, printing the actual data.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style


def grid_key(sp):
    return [(v["id"], v["lane"], round(v["pos"], 4), round(v["speed"], 4))
            for v in sp["vehicles"]]


def main():
    print("=" * 78)
    print("GROUND-TRUTH CHECK OF THE STRUCTURAL AUDIT")
    print("=" * 78)

    env = SUMODrivingEnv(Scenario(style=base_style()))

    # ---- Audit 5: does episode_seed actually change the grid? --------------
    print("\n--- Audit 5: seed sensitivity of the initial-state grid ---")
    keys = {}
    for s in (20000, 20001, 20002, 20003, 20004, 20100):
        sp = env.initial_state_spec(s, "N")
        k = tuple(grid_key(sp))
        keys[s] = k
        ego = [v for v in sp["vehicles"] if v["id"] == "ego"][0]
        nbs = [(v["id"], v["lane"], round(v["pos"], 1)) for v in sp["vehicles"]
               if v["id"] != "ego"]
        print(f"  seed {s}: ego pos={ego['pos']:.2f} speed={ego['speed']:.2f} "
              f"| {len(nbs)} nb {nbs}")
    uniq = len({v for v in keys.values()})
    print(f"\n  distinct grids over {len(keys)} seeds: {uniq}")
    # compare specific pairs
    same_adjacent = keys[20000] == keys[20001]
    print(f"  seed 20000 grid == seed 20001 grid: {same_adjacent}")
    if same_adjacent:
        print("  -> the audit was RIGHT: adjacent seeds give an identical grid.")
        print("     Root cause is in initial_state_spec's RNG seeding. A 1-step seed")
        print("     change must move the draw.")
        a = [v for v in env.initial_state_spec(20000, "N")["vehicles"]]
        b = [v for v in env.initial_state_spec(20001, "N")["vehicles"]]
        print("\n  side-by-side (seed 20000 vs 20001):")
        for x, y in zip(a, b):
            print(f"    {x['id']:<5} {x['pos']:9.3f} vs {y['pos']:9.3f}   "
                  f"{x['speed']:7.3f} vs {y['speed']:7.3f}   lane {x['lane']} vs {y['lane']}")
    else:
        print("  -> the audit was WRONG: seeds do change the grid. Its comparison")
        print("     logic was at fault, not the environment.")

    # ---- Audit 1: what SHOULD differ vs what does --------------------------
    print("\n--- Audit 1: style fields ---")
    n, s = base_style(), shift_style()
    for f in sorted(set(vars(n)) | vars(s)):
        a, b = getattr(n, f, "<absent>"), getattr(s, f, "<absent>")
        tag = "DIFFERS" if a != b else "same"
        print(f"  {f:<20} N={a!r:<10} S={b!r:<10} {tag}")
    print("\n  section 8 requires: the change is confined to NEIGHBOUR INTERACTION")
    print("  RESPONSE. Fields that are the same are therefore EXPECTED. The audit's")
    print("  requirement that all fields differ was over-strict; the real test is")
    print("  that no ROAD, vType-dynamics or observation field differs.")

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
