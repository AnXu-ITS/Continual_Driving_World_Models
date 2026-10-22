#!/usr/bin/env python3
"""
E5-B : collect driving episodes and train the compact world model.

Implements design document section 21 steps 5 and 6:
  step 5  build the compact SUMO action-conditioned JEPA world model
  step 6  verify base learnability

What is recorded per decision step:
  bev       (C, 128, 128) float32   the section 6.2 semantic BEV
  action    scalar                  the executable acceleration command
  geometry  (4,)                    gap, rel_speed, ego_speed, ego_accel
                                    -> the section 6.4 readout targets and the
                                       section 10.3 decision-utility chain

The base model is trained here ONCE and then frozen, exactly as section 6.4
requires: the readout and the encoder are never updated again.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import (BEV_CHANNELS, BEV_SIZE, EPISODE_STEPS, Scenario,
                         SUMODrivingEnv, base_style, shift_style)
from e5_world_model import DrivingWorldModel, train_base

OUT = "/opt/e5/runs/driving"


def egocentric_geometry(env, info) -> np.ndarray:
    """The section 6.4 readout targets, in the ego frame.

    gap       : bumper-to-bumper distance to the nearest SAME-LANE leader
                (BEV_RANGE_M if none) - an OBSERVED quantity
    rel_speed : that leader's speed minus ego speed
    ego_speed
    ego_accel
    lat_gap / lat_speed : nearest ADJACENT-lane vehicle ahead, kept for
                diagnostics and for the BEV's neighbour channel. NOT part of the
                longitudinal safety contract - see below.

    LANE SCOPE MATTERS, and getting it wrong produced a false safety violation.
    An earlier version took the nearest leader in the same OR an ADJACENT lane.
    In a trace that made the reported gap collapse from 31.78 m to 3.02 m in one
    step while the closing rate stayed POSITIVE (+6.54 m/s, i.e. pulling away) -
    impossible for a genuine car-following constraint. The cause was overtaking:
    the ego sat in lane 1 and passed a slower vehicle in lane 0, so the "gap" was
    measuring a vehicle it was driving past, 3.2 m away laterally.

    A same-lane leader is a car-following constraint. An adjacent-lane vehicle is
    not: the ego is not obliged to brake for it, and the safety contract must not
    pretend otherwise. Nothing here uses a hidden mechanism label.
    """
    from e5_sumo_env import BEV_RANGE_M, LANE_WIDTH
    ego = info["ego_after"]
    t = env._traci
    ego_lane = ego["lane"]

    gap, rel = BEV_RANGE_M, 0.0            # same-lane leader
    lat_gap, lat_speed = BEV_RANGE_M, 0.0  # nearest adjacent-lane vehicle ahead
    for vid in t.vehicle.getIDList():
        if vid == "ego":
            continue
        x, y = t.vehicle.getPosition(vid)
        dx = x - ego["x"]
        if dx <= 0:
            continue
        lane = t.vehicle.getLaneIndex(vid)
        if lane == ego_lane:
            if dx < gap:
                gap = float(dx)
                rel = float(t.vehicle.getSpeed(vid) - ego["speed"])
        elif abs(lane - ego_lane) == 1 and abs(y - ego["y"]) <= 2.0 * LANE_WIDTH:
            if dx < lat_gap:
                lat_gap = float(dx)
                lat_speed = float(t.vehicle.getSpeed(vid) - ego["speed"])
    return np.array([gap, rel, ego["speed"], ego["accel"],
                     lat_gap, lat_speed], dtype=np.float32)


def collect(style_name: str, n_episodes: int, seed0: int, policy: str = "idm"):
    """Collect episodes under one interaction mechanism.

    `policy` names an e5_policies controller. The default is now "idm", a competent
    car-following rule, NOT the exogenous random policy.

    WHY THE DEFAULT CHANGED (harness defect 3). The original default was
    `rs.uniform(-2.0, 1.5)`, so the base world model only ever saw the dynamics
    induced by random control. A predictor fitted on random-policy transitions
    cannot rank candidate action sequences usefully, and the section 6.4 planner
    built on it performed WORSE than random (measured: mean_min_gap 0.13 m vs
    1.12 m). Comparing F/E/P on such a base would compare how three adaptation
    rules cope with a bad starting point, not a competent one.

    The policy is a FIXED function of observable state: it never consults the world
    model, the method, the bundle or the block. That matters because otherwise the
    base training set would depend on what is being measured.
    """
    from e5_policies import get_policy
    style = base_style() if style_name == "N" else shift_style()
    sc = Scenario(style=style)
    env = SUMODrivingEnv(sc)
    pol = get_policy(policy, seed=seed0)
    eps = []
    for k in range(n_episodes):
        ep_seed = seed0 + k
        obs = env.reset(episode_seed=ep_seed, spec_id=style_name)
        bevs, acts, geos = [obs.copy()], [], []
        while not env.is_done():
            row = geos[-1] if geos else None
            gap = float(row[0]) if row is not None else None
            rel = float(row[1]) if row is not None else None
            v = float(row[2]) if row is not None else 0.0
            a = float(pol.act(gap, rel, v))
            obs, info = env.step(a)
            bevs.append(obs.copy())
            acts.append(info["action"])
            geos.append(egocentric_geometry(env, info))
        # bevs has T+1 entries (initial + one per action); actions/geoms have T.
        # Align by dropping the last BEV so every index has (obs_t, a_t, g_t).
        T = len(acts)
        eps.append({
            "bev": np.asarray(bevs[:T], dtype=np.float32),
            "action": np.asarray(acts, dtype=np.float32),
            "geometry": np.asarray(geos, dtype=np.float32),
            "spec_id": style_name,
            "episode_seed": ep_seed,
            "policy": policy,
        })
    env.close()
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-audit", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="idm",
                    help="e5_policies controller used to collect training data")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 76)
    print("E5-B  BASE WORLD MODEL TRAINING")
    print("=" * 76)
    print(f"device: {dev}   episodes: {args.n_train} train / {args.n_audit} audit")

    t0 = time.time()
    print("\n--- collecting training episodes (N mechanism) ---")
    train_eps = collect("N", args.n_train, seed0=1000, policy=args.policy)
    print(f"  {len(train_eps)} episodes, "
          f"{sum(e['bev'].shape[0] for e in train_eps)} steps, "
          f"{time.time()-t0:.1f}s")
    print(f"  bev {train_eps[0]['bev'].shape}  action {train_eps[0]['action'].shape}  "
          f"geometry {train_eps[0]['geometry'].shape}")

    print("\n--- collecting frozen audit episodes (N and S mechanisms) ---")
    # Design section 10.2: a FIXED independent audit panel, no gradient updates,
    # drawn from different seeds than training so it is not part of the fit.
    audit_N = collect("N", args.n_audit, seed0=9000, policy=args.policy)
    audit_S = collect("S", args.n_audit, seed0=9500, policy=args.policy)
    print(f"  audit N: {len(audit_N)} episodes   audit S: {len(audit_S)} episodes")

    print("\n--- building model ---")
    wm = DrivingWorldModel().to(dev)
    n_enc = sum(p.numel() for p in wm.encoder.parameters())
    n_pred = sum(p.numel() for p in wm.predictor.parameters())
    n_read = sum(p.numel() for p in wm.readout.parameters())
    n_adapt = sum(p.numel() for p in wm.ada_predictor_params)
    print(f"  frozen encoder     : {n_enc:,} params (requires_grad all False: "
          f"{all(not p.requires_grad for p in wm.encoder.parameters())})")
    print(f"  predictor          : {n_pred:,} params")
    print(f"  readout            : {n_read:,} params")
    print(f"  E5-adaptable set   : {n_adapt:,} of {n_pred:,} predictor params "
          f"({100.0*n_adapt/n_pred:.2f}%)  <- transformer.layers[-1] + transformer.norm")

    print("\n--- training predictor + readout (once, then frozen) ---")
    hist = train_base(train_eps, wm, epochs=args.epochs, batch_size=64,
                      lr=5e-4, seed=args.seed, device=dev)

    # ---- step 6: base learnability ------------------------------------------
    print("\n--- base learnability check (section 21 step 6) ---")
    first, last = hist[0]["pred"], hist[-1]["pred"]
    drop = (first - last) / first if first > 0 else 0.0
    print(f"  prediction MSE: epoch0 {first:.6f} -> epochN {last:.6f} "
          f"({100*drop:.1f}% reduction)")
    r_first, r_last = hist[0]["readout"], hist[-1]["readout"]
    print(f"  readout    MSE: epoch0 {r_first:.6f} -> epochN {r_last:.6f}")

    # representation collapse check: per-dimension std across a batch of latents
    with torch.no_grad():
        obs = torch.tensor(train_eps[0]["bev"][:32], dtype=torch.float32, device=dev)
        z = wm.encoder(obs)
        per_dim_std = z.reshape(-1, z.shape[-1]).std(dim=0).mean().item()
        per_tok_std = z.reshape(-1, z.shape[-2]).std(dim=0).mean().item()
    print(f"  latent per-dim std: {per_dim_std:.4f}   per-token std: {per_tok_std:.4f}")
    collapsed = per_dim_std < 1e-3
    print(f"  representation collapse: {collapsed}")

    # ---- action conditioning must be REAL, not assumed ----------------------
    print("\n--- action conditioning check (section 6.3) ---")
    with torch.no_grad():
        # The encoder maps (B, T, C, H, W) -> (B, T, n_tokens, latent), so feed a
        # (1, H, C, H, W) history. An earlier version passed a single frame and
        # got a 3-D tensor, which the predictor rejected.
        H = wm.history
        obs_hist = torch.tensor(train_eps[0]["bev"][:H][None], dtype=torch.float32,
                                device=dev)                    # (1, H, C, Hh, Ww)
        z_hist = wm.encoder(obs_hist)                          # (1, H, P, L)
        assert z_hist.dim() == 4, z_hist.shape
        a_low = torch.full((1, H), -4.5, device=dev)
        a_mid = torch.zeros((1, H), device=dev)
        a_high = torch.full((1, H), 2.6, device=dev)
        p_low = wm.predictor(z_hist, a_low)
        p_mid = wm.predictor(z_hist, a_mid)
        p_high = wm.predictor(z_hist, a_high)
        d_lm = float((p_low - p_mid).norm())
        d_mh = float((p_mid - p_high).norm())
        d_lh = float((p_low - p_high).norm())
        base = float(p_mid.norm())
    print(f"  ||F(z,-4.5) - F(z,0)|| = {d_lm:.4f}")
    print(f"  ||F(z, 0.0) - F(z,2.6)|| = {d_mh:.4f}")
    print(f"  ||F(z,-4.5) - F(z,2.6)|| = {d_lh:.4f}   (||F(z,0)|| = {base:.4f})")
    action_conditioned = d_lh > 1e-3 and d_lm > 1e-4
    print(f"  action conditioning: {action_conditioned}")

    # ---- save ---------------------------------------------------------------
    ckpt = os.path.join(args.out, "wm_base.pt")
    torch.save({
        "model": wm.state_dict(),
        "history": wm.history,
        "config": {"latent_dim": 64, "n_tokens": 16, "history": wm.history},
        "train_hist": hist,
        "n_train_episodes": len(train_eps),
        "seed": args.seed,
    }, ckpt)
    print(f"\n  saved: {ckpt}")

    # audit panels saved for the frozen independent audit (section 10.2)
    np.savez_compressed(os.path.join(args.out, "audit_panel.npz"),
                        **{"N_%d" % i: e["bev"] for i, e in enumerate(audit_N)})
    np.savez_compressed(os.path.join(args.out, "audit_panel_S.npz"),
                        **{"S_%d" % i: e["bev"] for i, e in enumerate(audit_S)})
    print(f"  audit panels: {args.out}/audit_panel.npz  ({len(audit_N)} N episodes)")
    print(f"                {args.out}/audit_panel_S.npz ({len(audit_S)} S episodes)")

    summary = {
        "n_train_episodes": len(train_eps),
        "n_audit_N": len(audit_N), "n_audit_S": len(audit_S),
        "predictor_params": n_pred, "readout_params": n_read,
        "encoder_params": n_enc, "adaptable_params": n_adapt,
        "adaptable_fraction": n_adapt / n_pred,
        "hist": hist,
        "pred_reduction_pct": 100 * drop,
        "latent_per_dim_std": per_dim_std,
        "collapsed": bool(collapsed),
        "action_conditioned": bool(action_conditioned),
        "action_deltas": {"low_mid": d_lm, "mid_high": d_mh, "low_high": d_lh},
        "readout_frozen": not any(p.requires_grad for p in wm.readout.parameters()),
        "encoder_frozen": not any(p.requires_grad for p in wm.encoder.parameters()),
        "device": dev,
    }
    with open(os.path.join(args.out, "base_training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  summary: {args.out}/base_training_summary.json")

    ok = (drop > 0.10) and (not collapsed) and action_conditioned
    print("\n" + "=" * 76)
    print(f"RESULT: base learnability {'PASS' if ok else 'FAIL'}")
    print(f"  pred MSE reduced {100*drop:.1f}% (need >10%)")
    print(f"  no collapse: {not collapsed}   action-conditioned: {action_conditioned}")
    print("=" * 76)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
