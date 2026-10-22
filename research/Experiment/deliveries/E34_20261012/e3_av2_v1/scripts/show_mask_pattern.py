"""Print the exact actor-valid mask pattern E3 produces for real fragmented tracks.

Needed because the convention determines whether the model can tell "recently observed"
from "observed long ago", and because a wrong assumption would make any mask test
meaningless. Prints valid-index runs rather than guessing.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DatasetConfig, ModelConfig, TensorSpec  # noqa: E402
from src.dataset import (  # noqa: E402
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
    select_actor_slots,
)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def main() -> int:
    files = sorted(glob.glob(str(Path(r"C:\E34_data\av2_motion\train") / "*" /
                               "scenario_*.parquet")))
    cfg, mcfg, spec = DatasetConfig(), ModelConfig(), TensorSpec()
    shown = 0
    for fp in files:
        p = Path(fp)
        scen = read_scenario_parquet(p)
        focal = scen.track(scen.focal_track_id)
        if focal is None or focal.object_type != "vehicle":
            continue
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, reason, _ = preprocess_scenario(scen, load_map_json(comp), spec, cfg, "p")
        if sample is None:
            continue
        val = sample.tensors["actor_valid"]
        ids, _ = select_actor_slots(scen, focal, cfg, mcfg.actor_slots)

        print(f"scenario {scen.scenario_id}  actors={len(ids)}")
        for slot in range(min(6, len(ids))):
            tr = scen.track(ids[slot])
            raw_runs = runs(tr.present) if tr is not None else []
            enc_runs = runs(np.asarray(val[slot]))
            print(f"  slot{slot} id={ids[slot][:10]:>10s} "
                  f"raw_present_runs={raw_runs[:4]} total={int(tr.present.sum())}")
            print(f"        encoded_runs={enc_runs[:4]} total={int(val[slot].sum())}")
        shown += 1
        if shown >= 3:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
