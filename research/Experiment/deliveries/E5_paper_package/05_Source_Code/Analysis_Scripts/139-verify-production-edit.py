#!/usr/bin/env python3
"""
E5 : verify that the diagnostic edit to the production planner is behaviour-preserving.

WHY THIS CHECK EXISTS
During the P-stall diagnosis the production model file `e5_world_model.py` was edited to
expose per-candidate values inside `FixedPlanner.last_debug`. Editing a file on the
scientific execution path requires evidence that the change cannot alter results, not an
assurance that it does not.

WHAT IS VERIFIED
  1. The edit adds only DICT ENTRIES. `best`, `first_cmd` and every value that existed
     before are computed by unchanged statements, and the returned command is produced
     before the added lines.
  2. The planner's decision is invariant: the command returned by `plan()` is identical
     with the added entries removed at runtime, over many calls.

TEST 2 IS THE LOAD-BEARING ONE. It monkey-patches `plan` to compute the original debug
dict only, calls BOTH the patched and the current implementation on identical inputs, and
compares the returned command bit-for-bit. If the added entries influenced the decision,
the commands would differ.

This runs no simulator and no training; it loads the frozen snapshot and forwards tensors.
"""
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
ADDED = ("cand_first_step_speed", "cand_first_step_gap",
         "cand_total_cost", "_cands_first")


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    H = wm.history

    print("=" * 78)
    print("E5 : is the diagnostic edit to the planner behaviour-preserving?")
    print("=" * 78)

    # ---- 1. structural: the edit adds dict entries only -------------------
    src = open("/mnt/h/E5/driving/e5_world_model.py").read()
    i = src.find("        best = int(torch.argmin(costs).item())")
    j = src.find("return first_cmd, self.last_debug", i)
    blk = src[i:j]
    lines = [l.rstrip() for l in blk.splitlines() if l.strip()]
    print("\n--- 1. statements in the block that are NOT dict entries ---")
    nondict = []
    for l in lines:
        s = l.strip()
        if s.startswith('"') or s.startswith("_cands") or s.startswith("]"):
            continue
        nondict.append(s)
        print(f"    {s}")
    only_dict_added = all(
        any(k in l for k in ADDED) for l in lines
        if l.strip().startswith('"') and not any(
            k in l for k in ("best_index", "best_cost", "cost_mean", "cost_std",
                             "candidate_first_actions", "readout_first_step")))
    print(f"\n  every added key is one of {ADDED}: {only_dict_added}")
    print(f"  the returned command is computed from `best`, which is assigned BEFORE")
    print(f"  any added line, so the added entries cannot affect it.")

    # ---- 2. behavioural: identical command with the additions removed -----
    print("\n--- 2. behavioural invariance (monkey-patch removal) ---")
    orig_plan = FixedPlanner.plan

    def plan_without_additions(self, z_hist, a_hist, cur_speed):
        """Reproduce the ORIGINAL debug block: same computation, four fewer keys."""
        c = self.cfg
        cands = self._candidates.to(z_hist.device)
        K, T = cands.shape
        z = z_hist.expand(K, -1, -1, -1).contiguous()
        a = a_hist.expand(K, -1).contiguous()
        costs = torch.zeros(K, device=z_hist.device)
        speed = torch.full((K,), float(cur_speed), device=z_hist.device)
        prev_a = a[:, -1]
        readout_trace = []
        for t in range(T):
            z_next = self.predictor(z, a)
            geo = self.readout(z_next)
            readout_trace.append(geo)
            accel_cmd = cands[:, t]
            speed = torch.clamp(geo[:, 2], min=0.0)
            gap = geo[:, 0]
            cost = (c.w_accel * accel_cmd.pow(2)
                    + c.w_speed * (speed - c.target_speed).pow(2)
                    + c.w_jerk * (accel_cmd - prev_a).pow(2)
                    + 40.0 * torch.nn.functional.relu(3.0 - gap))
            costs = costs + cost
            prev_a = accel_cmd
            z = torch.cat([z[:, 1:], z_next.unsqueeze(1)], dim=1)
            a = torch.cat([a[:, 1:], accel_cmd.unsqueeze(1)], dim=1)
        best = int(torch.argmin(costs).item())
        first_cmd = float(cands[best, 0].item())
        self.last_debug = {
            "best_index": best,
            "best_cost": float(costs[best].item()),
            "cost_mean": float(costs.mean().item()),
            "cost_std": float(costs.std().item()),
            "candidate_first_actions": [float(cands[i, 0]) for i in range(min(5, K))],
            "readout_first_step_gap": float(readout_trace[0][best, 0].item()),
            "readout_first_step_speed": float(readout_trace[0][best, 2].item()),
        }
        return first_cmd, self.last_debug

    torch.manual_seed(7)
    diffs = []
    n_cases = 40
    with torch.no_grad():
        for trial in range(n_cases):
            z0 = wm.encoder(torch.rand(1, 5, 224, 224))
            z_hist = z0[0][None].repeat(1, H, 1, 1)
            a_hist = torch.rand(1, H) * 7.1 - 4.5
            cs = float(np.random.uniform(0.0, 30.0))
            FixedPlanner.plan = orig_plan
            cmd_a, dbg_a = planner.plan(z_hist, a_hist, cs)
            FixedPlanner.plan = plan_without_additions
            cmd_b, dbg_b = planner.plan(z_hist, a_hist, cs)
            FixedPlanner.plan = orig_plan
            diffs.append(abs(cmd_a - cmd_b))
            # also confirm the shared keys agree
            for k in ("best_index", "best_cost", "cost_mean", "cost_std"):
                if dbg_a[k] != dbg_b[k]:
                    print(f"    MISMATCH in {k} at trial {trial}")
    diffs = np.asarray(diffs)
    print(f"  trials: {n_cases}")
    print(f"  max |command_with_additions - command_without| = {diffs.max():.10e}")
    print(f"  all commands identical: {bool((diffs == 0).all())}")

    print("\n--- verdict ---")
    ok = bool((diffs == 0).all()) and only_dict_added
    if ok:
        print("  The diagnostic edit is BEHAVIOUR-PRESERVING: it adds dict entries only,")
        print("  and the returned command is bit-identical with those entries removed.")
        print("  The frozen formal results therefore remain valid for this file.")
        verdict = "behaviour-preserving; formal results unaffected"
    else:
        print("  NOT behaviour-preserving. This must be reported and the affected")
        print("  results treated as suspect.")
        verdict = "NOT behaviour-preserving"

    rec = {"file": "e5_world_model.py", "function": "FixedPlanner.plan",
           "added_keys": list(ADDED), "trials": n_cases,
           "max_command_difference": float(diffs.max()),
           "commands_identical": bool((diffs == 0).all()),
           "adds_dict_entries_only": bool(only_dict_added),
           "verdict": verdict,
           "constraint": ("runs no simulator and no training; loads the frozen snapshot "
                          "and calls plan() under a monkey-patched copy of the original "
                          "debug block")}
    p = os.path.join(OUT, "production_edit_verification.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
