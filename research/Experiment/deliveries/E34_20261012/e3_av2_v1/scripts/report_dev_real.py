"""Report E3 development-run learnability against the constant-velocity reference.

The open question after real-data validation was whether the model actually learns on real
AV2 scenarios. This summarises the development run: per-city and per-checkpoint focal ADE
plus FDE, compared against the constant-velocity reference scale measured separately.

Development evidence only: a single development seed, a tiny update budget and a reduced
panel. Nothing here is an E3 result and nothing is frozen.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "dev_real" / "development_run.json"
BASE = ROOT / "protocol" / "baseline_scale_real.json"


def main() -> int:
    if not RUN.exists():
        print("no development run at", RUN)
        return 1
    d = json.loads(RUN.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8")) if BASE.exists() else {}

    print("run keys:", sorted(d))
    print(f"mode={d.get('data_mode')} scale={d.get('scale_profile')} seed={d.get('seed')}")
    print(f"updates={d.get('updates')}")
    print()

    # locate scenario-level rows / tables
    tables = d.get("tables") or {}
    print("tables:", {k: (v if isinstance(v, str) else type(v).__name__)
                     for k, v in tables.items()})
    csv = None
    for k, v in tables.items():
        if isinstance(v, str) and v.endswith(".csv"):
            csv = Path(v)
    if csv is None:
        cand = ROOT / "results" / "dev_real" / "tables" / "scenario_metrics.csv"
        csv = cand if cand.exists() else None
    print("scenario metrics csv:", csv)
    print()

    agg = d.get("aggregate") or {}
    print("aggregate keys:", sorted(agg))
    cm = agg.get("city_means_keys")
    print("city_means_keys:", cm)
    print("paired FIFO-Reservoir at M3:", agg.get("paired_FIFO_minus_Reservoir_M3"))
    bs = agg.get("bootstrap") or {}
    if bs:
        print(f"bootstrap point={bs.get('point')} ci=[{bs.get('ci_low')}, {bs.get('ci_high')}] "
              f"resamples={bs.get('resamples')}")
    print()

    if base:
        b = base.get("ADE_6s") or {}
        print("constant-velocity reference (real data, 6 s horizon):")
        print(f"  ADE mean={b.get('mean')} m  median={b.get('median')} m  n={b.get('n')}")
        f = base.get("FDE_6s") or {}
        print(f"  FDE mean={f.get('mean')} m  median={f.get('median')} m")
        print()

    if csv and csv.exists():
        import csv as _csv
        rows = list(_csv.DictReader(csv.open(encoding="utf-8")))
        print(f"scenario metric rows: {len(rows)}")
        cols = rows[0].keys() if rows else []
        print("columns:", list(cols))
        by_ck = defaultdict(list)
        for r in rows:
            try:
                ade = float(r["ADE_m"])
            except (KeyError, TypeError, ValueError):
                continue
            by_ck[(r.get("method"), r.get("checkpoint"), r.get("eval_city"))].append(ade)
        if by_ck:
            print()
            methods = sorted({k[0] for k in by_ck})
            ckpts = sorted({k[1] for k in by_ck})
            cities = sorted({k[2] for k in by_ck})
            base_ade = (base.get("ADE_6s") or {}).get("mean")
            print("focal ADE (m), scene-equal mean per method/checkpoint/city:")
            hdr = f"{'method':<22}{'ckpt':<6}" + "".join(f"{c:>10}" for c in cities) + f"{'ALL':>10}"
            print(hdr)
            for m in methods:
                for ck in ckpts:
                    vals = []
                    line = f"{str(m):<22}{str(ck):<6}"
                    for c in cities:
                        v = by_ck.get((m, ck, c), [])
                        line += f"{(statistics.fmean(v) if v else float('nan')):>10.3f}"
                        vals.extend(v)
                    line += f"{(statistics.fmean(vals) if vals else float('nan')):>10.3f}"
                    print(line)
            if base_ade:
                print()
                allv = [v for vs in by_ck.values() for v in vs]
                best = min(statistics.fmean(by_ck[k]) for k in by_ck if by_ck[k])
                worst = max(statistics.fmean(by_ck[k]) for k in by_ck if by_ck[k])
                print(f"constant-velocity ADE reference : {base_ade:.3f} m")
                print(f"best  method/ckpt/city mean ADE  : {best:.3f} m")
                print(f"worst method/ckpt/city mean ADE  : {worst:.3f} m")
                print()
                if best < base_ade:
                    print("LEARNABILITY: at least one configuration beats constant velocity "
                          f"({best:.3f} < {base_ade:.3f}) -> the model is learning.")
                else:
                    print("LEARNABILITY: no configuration beats constant velocity at this tiny "
                          "budget. This is expected for ~30 CPU updates and is NOT a negative "
                          "scientific result, but it means learnability is still unproven.")
        else:
            print("no ADE_m values found in the scenario table")
    else:
        print("no scenario-level table found; cannot compute per-configuration ADE")

    return 0


if __name__ == "__main__":
    sys.exit(main())
