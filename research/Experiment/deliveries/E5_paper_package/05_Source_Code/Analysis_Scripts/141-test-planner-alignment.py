#!/usr/bin/env python3
"""
E5 v2 : independent tests for the planner's action/prediction temporal alignment.

The instruction requires tests of six kinds and explicitly forbids treating "the selected
candidate id changed" as evidence that the alignment is fixed. The tests below therefore
measure the PROPERTY (does the candidate's own action determine the prediction scored with
it?) rather than any downstream selection statistic.

  1. same history, different first action, same follow-up actions
  2. same first action, different follow-up actions
  3. completely identical candidates (a degenerate control)
  4. one-step and multi-step prediction
  5. analytically computable kinematics
  6. a real SUMO execution trace

The decisive test is 1: it isolates the candidate's FIRST action and asks whether the
prediction that is scored against it depends on it.

Run directly:  python 141-test-planner-alignment.py
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def make_wm(dev="cpu"):
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    return wm, ck["history"]


def planner_with_candidates(wm, alignment, cand_seqs):
    """Build a planner whose candidate set is EXACTLY the supplied sequences, so the
    test controls the candidates instead of accepting the fixed random set."""
    plc = FixedPlannerV2(wm.predictor, wm.readout, V2PlannerConfig(seed=0),
                         alignment=alignment)
    plc._candidates = torch.tensor(np.asarray(cand_seqs, dtype=np.float32))
    return plc


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    wm, H = make_wm(dev)
    print("=" * 78)
    print("E5 v2 : planner action/prediction alignment tests")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}   history H={H}\n")

    torch.manual_seed(11)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    z_hist = z0[0][None].repeat(1, H, 1, 1).contiguous()
    a_hist = torch.zeros(1, H)

    # ------------------------------------------------------------------ 1
    print("--- 1. same history, different FIRST action, same follow-up ---")
    # candidate A: first action -4.5 then zeros; candidate B: +2.6 then zeros.
    # Only the first action differs, so any difference in the FIRST-step prediction is
    # caused by the first action alone.
    A = [-4.5] + [0.0] * 7
    B = [+2.6] + [0.0] * 7
    res = {}
    for align in ("v1", "v2"):
        plc = planner_with_candidates(wm, align, [A, B])
        _, dbg = plc.plan(z_hist, a_hist, 15.0)
        g = np.asarray(dbg["cand_first_step_gap"], float)
        s = np.asarray(dbg["cand_first_step_speed"], float)
        res[align] = {"dgap": float(abs(g[0] - g[1])), "dspeed": float(abs(s[0] - s[1]))}
        print(f"    {align}: |gap(A)-gap(B)| = {res[align]['dgap']:.8f}   "
              f"|speed(A)-speed(B)| = {res[align]['dspeed']:.8f}")
    check("v2: first-step prediction DEPENDS on the candidate's first action",
          res["v2"]["dgap"] > 1e-3, f"dgap={res['v2']['dgap']:.6f}")
    check("v1: first-step prediction is INSENSITIVE to the first action (the defect)",
          res["v1"]["dgap"] < 1e-4, f"dgap={res['v1']['dgap']:.8f}")
    check("v2 sensitivity exceeds v1 by a large factor",
          res["v2"]["dgap"] > 100 * max(res["v1"]["dgap"], 1e-12))

    # ------------------------------------------------------------------ 2
    print("\n--- 2. same FIRST action, different follow-up actions ---")
    # Here the first-step prediction should be IDENTICAL under both alignments, because
    # the first step only depends on the first action. Later steps must differ.
    C = [-1.0] + [0.0] * 7
    D = [-1.0] + [+2.6] * 7
    for align in ("v1", "v2"):
        plc = planner_with_candidates(wm, align, [C, D])
        _, dbg = plc.plan(z_hist, a_hist, 15.0)
        g = np.asarray(dbg["cand_first_step_gap"], float)
        c = np.asarray(dbg["cand_total_cost"], float)
        print(f"    {align}: |gap(C)-gap(D)| at step 0 = {abs(g[0]-g[1]):.8f}   "
              f"|total cost(C)-cost(D)| = {abs(c[0]-c[1]):.6f}")
        check(f"{align}: step-0 prediction insensitive to the FOLLOW-UP actions",
              abs(g[0] - g[1]) < 1e-6)
        check(f"{align}: total horizon cost DOES depend on the follow-up actions",
              abs(c[0] - c[1]) > 1e-3, f"dcost={abs(c[0]-c[1]):.6f}")

    # ------------------------------------------------------------------ 3
    print("\n--- 3. completely identical candidates (degenerate control) ---")
    E = [-1.0] * 8
    for align in ("v1", "v2"):
        plc = planner_with_candidates(wm, align, [E, list(E)])
        _, dbg = plc.plan(z_hist, a_hist, 15.0)
        g = np.asarray(dbg["cand_first_step_gap"], float)
        c = np.asarray(dbg["cand_total_cost"], float)
        check(f"{align}: identical candidates give identical predictions",
              abs(g[0] - g[1]) == 0.0)
        check(f"{align}: identical candidates give identical costs",
              abs(c[0] - c[1]) < 1e-9, f"dcost={abs(c[0]-c[1]):.3e}")

    # ------------------------------------------------------------------ 4
    print("\n--- 4. one-step and multi-step prediction ---")
    for horizon in (1, 2, 8):
        cfg = V2PlannerConfig(horizon=horizon)
        plc = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")
        _, dbg = plc.plan(z_hist, a_hist, 15.0)
        K = len(dbg["cand_total_cost"])
        check(f"horizon={horizon}: all {K} candidates scored", K == cfg.n_candidates)
        g = np.asarray(dbg["cand_first_step_gap"], float)
        check(f"horizon={horizon}: first-step predictions vary across candidates",
              np.ptp(g) > 1e-4, f"ptp={np.ptp(g):.6f}")

    # ------------------------------------------------------------------ 5
    print("\n--- 5. analytically computable kinematics ---")
    # The readout is a REGRESSOR trained on observed geometry, not a physics simulator, so
    # the right test is not "does it reproduce kinematics" but "is its response consistent
    # with the action, and distinguishable".
    #
    # An earlier version of this test asserted MONOTONICITY (accelerating candidate
    # predicted no slower than the braking one) and FAILED. That was a defect in the TEST,
    # not in the alignment: the readout's speed response is measurably NON-MONOTONIC, with
    # a minimum near a = +0.06 m/s^2 (143-readout-local-slope.py). The assertion is
    # therefore replaced by the two claims the data actually supports.
    seq_brake = [-4.5] * 8
    seq_accel = [+2.6] * 8
    plc = planner_with_candidates(wm, "v2", [seq_brake, seq_accel])
    _, dbg = plc.plan(z_hist, a_hist, 0.0)
    sb = dbg["cand_first_step_speed"][0]
    sa = dbg["cand_first_step_speed"][1]
    print(f"    readout speed: braking candidate {sb:.4f}  accelerating candidate {sa:.4f}")
    check("v2: the two candidates ARE distinguishable by the readout",
          abs(sa - sb) > 1e-4, f"|d|={abs(sa-sb):.6f}")

    # the accelerating side must carry the physically sensible sign
    plc2 = planner_with_candidates(wm, "v2", [[0.0] * 8, [+2.6] * 8])
    _, dbg2 = plc2.plan(z_hist, a_hist, 0.0)
    s0 = dbg2["cand_first_step_speed"][0]
    s2 = dbg2["cand_first_step_speed"][1]
    print(f"    accelerating side: a=0.0 -> {s0:.4f}   a=+2.6 -> {s2:.4f}")
    check("v2: on the ACCELERATING side the response sign is sensible",
          s2 > s0, f"{s2:.4f} > {s0:.4f}")
    print("    NOTE: on the BRAKING side the response is perverse (harder braking")
    print("    predicts a higher speed; minimum near a=+0.06). That is a READOUT")
    print("    property, reported separately in readout_local_slope.json, and is NOT")
    print("    asserted here as an alignment requirement.")

    # ------------------------------------------------------------------ 6
    print("\n--- 6. real SUMO execution trace ---")
    try:
        from e5_sumo_env import Scenario, SUMODrivingEnv, base_style
        env = SUMODrivingEnv(Scenario(style=base_style()))
        obs = env.reset(episode_seed=700000, spec_id="N")
        with torch.no_grad():
            zt = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh = [zt] * H
        ah = [0.0] * H
        real_hist = None
        for _ in range(H + 2):
            with torch.no_grad():
                zv = torch.stack(zh[-H:])[None]
                av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
                a, _ = FixedPlannerV2(wm.predictor, wm.readout,
                                      alignment="v2").plan(zv, av, 20.0)
            obs, info = env.step(a)
            with torch.no_grad():
                zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
            zh.append(zn)
            ah.append(float(info["action"]))
        env.close()
        zv = torch.stack(zh[-H:])[None]
        av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
        real_hist = (zv, av)
        print(f"    real history: ego speed {info['ego_after']['speed']:.3f} m/s, "
              f"executed actions {[round(x,3) for x in ah[-H:]]}")
        A2 = [-4.5] + [0.0] * 7
        B2 = [+2.6] + [0.0] * 7
        for align in ("v1", "v2"):
            plc = planner_with_candidates(wm, align, [A2, B2])
            _, dbg = plc.plan(zv, av, float(info["ego_after"]["speed"]))
            g = np.asarray(dbg["cand_first_step_gap"], float)
            print(f"    {align} on real trace: |gap(A)-gap(B)| = {abs(g[0]-g[1]):.8f}")
            if align == "v2":
                check("v2 on a real SUMO trace: first-step prediction responds to the "
                      "candidate's first action", abs(g[0] - g[1]) > 1e-3)
            else:
                check("v1 on a real SUMO trace: first-step prediction does NOT respond "
                      "(the defect reproduces on real data)", abs(g[0] - g[1]) < 1e-4)
        # the caller's a_hist must be untouched
        check("the caller's a_hist tensor is not mutated by plan()",
              torch.equal(av, torch.tensor(ah[-H:], dtype=torch.float32)[None]))
    except Exception as e:
        check("real SUMO trace test ran", False, f"{type(e).__name__}: {e}")

    print("\n" + "=" * 78)
    print(f"RESULT: {'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
    print("=" * 78)

    rec = {"snapshot": sha256_file(BASE_CKPT)[:16], "history": H,
           "test1_first_action_sensitivity": res,
           "failures": FAILS, "passed": not FAILS,
           "note": ("the decisive test is 1: it isolates the candidate's first action and "
                    "asks whether the prediction scored against it depends on it. "
                    "No test relies on the selected candidate id changing.")}
    with open(os.path.join(OUT, "planner_alignment_tests.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/planner_alignment_tests.json")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
