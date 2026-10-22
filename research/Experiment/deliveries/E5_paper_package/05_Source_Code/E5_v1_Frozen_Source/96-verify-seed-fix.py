#!/usr/bin/env python3
"""
E5 : verify the seed-derivation fix.

Before the fix, episode seeds 20000..20029 ALL derived rng_seed 808614990 and
therefore produced a bit-identical vehicle grid, because
    int.from_bytes(ascii_key, "little") % (2**31)
only ever saw the digits above the last two (2**31 is divisible by 256, and the last
two ASCII digits live in the low 2 bytes).

After digesting the key with sha256, consecutive seeds must produce distinct grids.
This asserts that, and reports the distribution so a silent re-collapse cannot pass.
"""
import sys

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style

print("=" * 78)
print("E5  SEED DERIVATION FIX VERIFICATION")
print("=" * 78)

for style_name, style in (("N", base_style()), ("S", shift_style())):
    env = SUMODrivingEnv(Scenario(style=style))
    grids = {}
    rng_seeds = set()
    ego_positions = []
    for s in range(20000, 20041):
        sp = env.initial_state_spec(s, style_name)
        rng_seeds.add(sp["rng_seed"])
        k = tuple((v["id"], v["lane"], round(v["pos"], 3)) for v in sp["vehicles"])
        grids.setdefault(k, []).append(s)
        ego = [v for v in sp["vehicles"] if v["id"] == "ego"][0]
        ego_positions.append(ego["pos"])
    env.close()

    n_distinct = len(grids)
    collisions = {k: v for k, v in grids.items() if len(v) > 1}
    print(f"\n--- mechanism {style_name} ---")
    print(f"  episodes tested          : 41")
    print(f"  distinct rng_seeds       : {len(rng_seeds)}")
    print(f"  distinct vehicle grids   : {n_distinct}")
    print(f"  grid collisions          : {len(collisions)}")
    print(f"  ego position range       : "
          f"[{min(ego_positions):.1f}, {max(ego_positions):.1f}]  "
          f"(span {max(ego_positions)-min(ego_positions):.1f} m)")
    if collisions:
        for k, v in list(collisions.items())[:3]:
            print(f"    COLLISION: seeds {v} share a grid")
    ok = n_distinct == 41 and len(rng_seeds) == 41
    print(f"  verdict: {'PASS - every seed is distinct' if ok else 'FAIL'}")

print("\n" + "=" * 78)
print("Root cause (kept here so a regression is recognisable):")
print("  int.from_bytes(b'N|20000', 'little') % (2**31)")
print("  - the key is pure ASCII, so every byte has bit 7 clear -> multiple of 256")
print("  - 2**31 is divisible by 256, and the last two ASCII digits occupy the low")
print("    2 bytes, so (x + d) mod 2**31 == (x mod 2**31) + d for d < 65536")
print("  - therefore only the digits ABOVE the last two affected the seed, and")
print("    consecutive episode seeds collapsed onto one value")
print("Fix: seed = int.from_bytes(sha256(key).digest()[:4], 'little')")
print("=" * 78)
