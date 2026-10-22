#!/usr/bin/env python3
"""
E5 v2 : data collection with CORRECTED geometry labels and an observation mask.

WHAT DIFFERS FROM v1 COLLECTION
  * labels come from `e5_geometry_v2.read_step`, which uses SUMO's own leader lookup,
    computes true bumper-to-bumper clearance, carries leader identity, and returns None
    (not a sentinel) when there is no leader;
  * a per-step MASK marks which target entries are real, so an absent leader contributes
    no gradient instead of a fabricated 0.0;
  * the target vector is the 4-D named schema, so the readout has no dependence on the
    6-column vector that v1 accumulated.

WHAT DOES NOT DIFFER
The BEV observation, the policy, the episode seeds and the action interface are v1's. This
is deliberate: the collection change must be confined to the LABELS, otherwise a later
comparison between v1 and v2 readouts would confound the label correction with a data
change.

It writes to /opt/e5/runs/v2_dev and reads the frozen snapshot; it does not touch
/opt/e5/runs/formal1.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES, closing_speed, read_step
from e5_policies import get_policy
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style

OUT = "/opt/e5/runs/v2_dev"
DT = 0.5


def collect_v2(style_name, n_episodes, seed0, policy="idm", dev="cpu"):
    """Collect episodes with corrected labels. Returns a list of episode dicts."""
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    pol = get_policy(policy, seed=seed0)
    eps = []
    for k in range(n_episodes):
        ep_seed = seed0 + k
        obs = env.reset(episode_seed=ep_seed, spec_id=style_name)
        bevs, acts = [obs.copy()], []
        steps = []
        prev = None
        while not env.is_done():
            row = steps[-1] if steps else None
            gap = row.bumper_gap_m if row is not None else None
            rel = row.leader_rel_speed_ms if row is not None else None
            v = row.ego_speed_ms if row is not None else 0.0
            a = float(pol.act(gap, rel, v))
            obs, info = env.step(a)
            st = read_step(env, info)
            st.closing_speed_ms = closing_speed(prev, st, DT)
            steps.append(st)
            prev = st
            bevs.append(obs.copy())
            acts.append(info["action"])
        T = len(acts)
        geo = np.stack([s.targets() for s in steps]).astype(np.float32)
        mask = np.stack([s.targets_with_mask()[1] for s in steps]).astype(np.float32)
        eps.append({
            "bev": np.asarray(bevs[:T], dtype=np.float32),
            "action": np.asarray(acts, dtype=np.float32),
            "geometry": geo, "geometry_mask": mask,
            "target_names": list(TARGET_NAMES),
            "spec_id": style_name, "episode_seed": ep_seed, "policy": policy,
            # diagnostics, not consumed by training
            "_leader_ids": [s.leader_id for s in steps],
            "_bumper_gap": [s.bumper_gap_m for s in steps],
            "_centre_gap": [s.centre_gap_m for s in steps],
            "_closing": [s.closing_speed_ms for s in steps],
            "_comparable": [s.comparable for s in steps],
        })
    env.close()
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="N")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--policy", default="idm")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print("E5 v2 : collection with corrected geometry labels")
    print("=" * 78)
    print(f"style={args.style} episodes={args.episodes} seed0={args.seed0} "
          f"policy={args.policy}")
    print(f"targets: {list(TARGET_NAMES)}\n")

    eps = collect_v2(args.style, args.episodes, args.seed0, args.policy)

    n_steps = sum(len(e["action"]) for e in eps)
    masks = np.concatenate([e["geometry_mask"] for e in eps])
    gaps = np.concatenate([[g if g is not None else np.nan for g in e["_bumper_gap"]]
                           for e in eps])
    cent = np.concatenate([[g if g is not None else np.nan for g in e["_centre_gap"]]
                           for e in eps])
    have_leader = np.isfinite(gaps)
    print(f"episodes: {len(eps)}   steps: {n_steps}")
    print(f"steps WITH a leader      : {int(have_leader.sum())} "
          f"({100*have_leader.mean():.1f}%)")
    print(f"steps with NO leader     : {int((~have_leader).sum())} "
          f"({100*(~have_leader).mean():.1f}%)   -> encoded as None + mask 0")
    print(f"mask column sums (should match the above):")
    for i, nm in enumerate(TARGET_NAMES):
        print(f"  {nm:<22} observed {int(masks[:, i].sum())}/{len(masks)}")
    if have_leader.any():
        print(f"\nbumper clearance where a leader exists: min={np.nanmin(gaps):.3f} "
              f"mean={np.nanmean(gaps):.3f} max={np.nanmax(gaps):.3f}")
        d = cent[have_leader] - gaps[have_leader]
        print(f"centre-minus-bumper offset: mean={np.nanmean(d):.4f} "
              f"min={np.nanmin(d):.4f} max={np.nanmax(d):.4f}  "
              f"(expected ~ half the sum of two 5 m vehicles = 5.0)")
    # identity-continuity check on the derived closing speed
    n_switch = 0
    n_close = 0
    for e in eps:
        ids = e["_leader_ids"]
        for i in range(1, len(ids)):
            if ids[i] is not None and ids[i - 1] is not None and ids[i] != ids[i - 1]:
                n_switch += 1
        n_close += sum(1 for c in e["_closing"] if c is not None)
    print(f"\nleader identity changes       : {n_switch}")
    print(f"closing speeds actually formed: {n_close}  "
          f"(None is returned across an identity change)")
    print(f"=> the corrected channel forms a closing speed only within one identity")

    # persist as a torch file so training can load it directly
    p = os.path.join(args.out, f"episodes_{args.tag}.pt")
    torch.save(eps, p)
    meta = {"tag": args.tag, "style": args.style, "episodes": len(eps),
            "steps": n_steps, "policy": args.policy,
            "targets": list(TARGET_NAMES),
            "steps_with_leader": int(have_leader.sum()),
            "steps_without_leader": int((~have_leader).sum()),
            "identity_changes": n_switch, "closing_speeds_formed": n_close,
            "centre_minus_bumper_mean": float(np.nanmean(d)) if have_leader.any() else None,
            "path": p}
    with open(os.path.join(args.out, f"collection_{args.tag}.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
