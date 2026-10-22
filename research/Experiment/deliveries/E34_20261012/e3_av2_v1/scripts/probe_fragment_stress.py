"""Stress E3's actor-slot selection on REAL fragmented tracks.

Why this matters
----------------
On the real archive only 18.5% of tracks span all 110 timesteps; the rest are fragments.
`select_actor_slots` only requires the track to be *present at t=49*, so a neighbour whose
fragment begins at the origin contributes a history of a single valid point. The protocol
(5.1, 4.3) requires zero-filled gaps to always be accompanied by a mask, so the pipeline
must handle these without leaking future information and without crashing.

This measures, on real parquet files:
  * how many selected context actors are fragments, and how short
  * whether any selected actor has 0 or 1 valid history points
  * whether the produced tensors keep the mask consistent with the zero fill
  * whether padded (unused) slots are inert
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    HISTORY_STEPS,
    ORIGIN_INDEX,
    DatasetConfig,
    ModelConfig,
    TensorSpec,
)
from src.dataset import (  # noqa: E402
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
    select_actor_slots,
)

ROOT = Path(r"C:\E34_data\av2_motion")
OUT = Path(__file__).resolve().parents[1] / "protocol" / "fragment_stress.json"
N = 300


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no real data")
        return 1
    cfg = DatasetConfig()
    mcfg = ModelConfig()
    spec = TensorSpec()
    n_slots = mcfg.actor_slots

    hist_counts = Counter()          # valid history points among SELECTED context actors
    n_ctx = Counter()                # context actors per scenario
    n_frag = 0
    n_ctx_total = 0
    n_zero_hist = 0
    n_one_hist = 0
    mask_ok = fill_ok = 0
    mask_bad = []
    pad_inert_ok = 0
    pad_checked = 0
    excluded = Counter()
    built = 0
    track_len_pool = Counter()

    for fp in files:
        p = Path(fp)
        scen = read_scenario_parquet(p)
        focal = scen.track(scen.focal_track_id)
        if focal is None:
            excluded["focal_absent"] += 1
            continue

        ids, _dist = select_actor_slots(scen, focal, cfg, n_slots)
        n_ctx[len(ids)] += 1
        for tid in ids:
            tr = scen.track(tid)
            if tr is None:
                continue
            n_ctx_total += 1
            present = tr.present
            n_hist = int(np.count_nonzero(present[:HISTORY_STEPS]))
            hist_counts[n_hist] += 1
            track_len_pool[int(np.count_nonzero(present))] += 1
            if n_hist == 0:
                n_zero_hist += 1
            if n_hist == 1:
                n_one_hist += 1
            if n_hist < HISTORY_STEPS:
                n_frag += 1

        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        map_data = load_map_json(comp) if comp.exists() else None
        sample, reason, _stats = preprocess_scenario(scen, map_data, spec, cfg,
                                                     provenance_group_id="probe")
        if sample is None:
            excluded[reason or "unknown"] += 1
            continue
        built += 1

        t = sample.tensors
        obs = t["actor_states"]
        val = t["actor_valid"]

        # Mask consistency (protocol 5.1): wherever the mask is False the state must be
        # exactly zero. Broadcasting is per-slot, so expand the mask over the state dim.
        invalid = ~val
        if invalid.any():
            zero_where_invalid = float(np.abs(obs[invalid]).max())
        else:
            zero_where_invalid = 0.0
        if zero_where_invalid == 0.0:
            fill_ok += 1
        elif len(mask_bad) < 5:
            mask_bad.append(f"{scen.scenario_id}: nonzero {zero_where_invalid}")

        # The mask must be a contiguous history prefix per slot: no interior holes, because
        # the state vector is fixed at 6 components (protocol 5.1) and a mid-history gap is
        # compacted away. A hole would mean the mask and the data disagree.
        prefix_ok = bool(np.all(np.diff(val.astype(np.int8), axis=-1) <= 0))
        if prefix_ok:
            mask_ok += 1
        elif len(mask_bad) < 5:
            mask_bad.append(f"{scen.scenario_id}: mask is not a contiguous prefix")

        # padded slots (beyond the selected actors) must be fully invalid
        n_used = len(ids)
        if n_used < n_slots:
            pad_checked += 1
            if not val[n_used:].any():
                pad_inert_ok += 1

    report = {
        "script": "scripts/probe_fragment_stress.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_files": len(files),
        "samples_built": built,
        "excluded": dict(excluded),
        "context_actors_selected_total": n_ctx_total,
        "selected_actors_that_are_fragments": n_frag,
        "selected_actors_with_zero_history": n_zero_hist,
        "selected_actors_with_one_history_point": n_one_hist,
        "valid_history_count_histogram": {str(k): v for k, v in sorted(hist_counts.items())},
        "selected_track_length_histogram_top": dict(track_len_pool.most_common(10)),
        "actors_per_scenario_histogram": {str(k): v for k, v in sorted(n_ctx.items())},
        "zero_fill_where_masked_ok": fill_ok,
        "mask_violations": mask_bad,
        "padded_slots_checked": pad_checked,
        "padded_slots_inert": pad_inert_ok,
    }

    print(f"scenarios               : {len(files)}")
    print(f"samples built           : {built}")
    print(f"excluded                : {dict(excluded)}")
    print(f"selected context actors : {n_ctx_total}")
    print(f"  of which fragments    : {n_frag} "
          f"({100*n_frag/max(n_ctx_total,1):.1f}%)")
    print(f"  zero valid history    : {n_zero_hist}")
    print(f"  exactly 1 history pt  : {n_one_hist}")
    print(f"valid-history histogram : {dict(sorted(hist_counts.items()))}")
    print(f"actors per scenario     : {dict(sorted(n_ctx.items()))}")
    print(f"zero-fill-where-masked  : {fill_ok}/{built}")
    print(f"padded slots inert      : {pad_inert_ok}/{pad_checked}")
    if mask_bad:
        print("MASK VIOLATIONS:")
        for m in mask_bad:
            print("   ", m)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
