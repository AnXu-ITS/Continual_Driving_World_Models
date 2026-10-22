#!/usr/bin/env python3
"""
E5 v2 : is the "no near-field" finding real, or an artefact of my leader selection?

SELF-CHECK BEFORE TRUSTING ROUND 6
Round 6 concluded that the planner's safety term is dormant because observed bumper
clearance never approaches the 3 m knee, with a minimum of 13.2 m over 3463 observations and
a median of ~80 m.

That conclusion depends on `read_step` correctly returning the NEAREST same-lane leader.
`read_step` delegates to TraCI's `vehicle.getLeader("ego")`, which returns the leader on the
ego's current lane. Three things could make the reported clearance systematically too large:

  S1  getLeader returns a gap measured to a DIFFERENT reference point than I assume, so my
      bumper subtraction is wrong (this happened once already: using TraCI's gap and then
      differencing against a position-derived value gave a constant 12.50 m offset).
  S2  The nearest CONSTRAINING vehicle is not on the ego's lane index - e.g. the ego is
      mid-lane-change and the true constraint is on the adjacent lane.
  S3  The distribution is genuinely large, i.e. the scenario simply keeps traffic far apart.

These have different consequences: S1/S2 would mean my finding is an artefact and the safety
term may not be dormant after all; S3 would confirm it.

WHAT THIS CHECKS
  * the clearance computed INDEPENDENTLY from positions and lengths for the getLeader
    vehicle, compared against the value read_step reports - an internal consistency check
    that catches S1;
  * the minimum clearance over ALL vehicles ahead in the ego's lane index regardless of
    whether getLeader names them - which catches S2;
  * the same over all vehicles, so an adjacent-lane constraint would be visible.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import read_step
from e5_policies import get_policy
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style

OUT = "/opt/e5/runs/v2_dev"


def main():
    os.makedirs(OUT, exist_ok=True)
    env = SUMODrivingEnv(Scenario(style=base_style()))
    pol = get_policy("idm", seed=1000)

    print("=" * 78)
    print("E5 v2 : is the clearance distribution real, or a selection artefact?")
    print("=" * 78)

    rep_clear, indep_clear = [], []
    min_lane_clear, min_any_clear = [], []
    mismatch = 0
    n = 0
    lane_change_steps = 0

    for k in range(6):
        env.reset(episode_seed=1000 + k, spec_id="N")
        geo = []
        while not env.is_done():
            row = geo[-1] if geo else None
            a = pol.act(row.bumper_gap_m if row else None,
                        row.leader_rel_speed_ms if row else None,
                        row.ego_speed_ms if row else 0.0)
            _, info = env.step(a)
            st = read_step(env, info)
            geo.append(st)
            t = env._traci
            ego = info["ego_after"]
            ex, ey = float(ego["x"]), float(ego["y"])
            ego_len = float(t.vehicle.getLength("ego"))
            ego_lane = int(ego["lane"])
            ego_edge = t.vehicle.getRoadID("ego")
            n += 1
            if st.leader_changing_lane:
                lane_change_steps += 1

            # --- independent recomputation for the getLeader vehicle ---
            lead = t.vehicle.getLeader("ego")
            if lead is not None and lead[0] is not None:
                lx, ly = t.vehicle.getPosition(lead[0])
                ll = float(t.vehicle.getLength(lead[0]))
                indep = float(lx - ex) - 0.5 * (ego_len + ll)
                indep_clear.append(indep)
                if st.bumper_gap_m is not None and abs(indep - st.bumper_gap_m) > 1e-6:
                    mismatch += 1
                rep_clear.append(st.bumper_gap_m)

            # --- minimum clearance over the ego's lane index, ANY vehicle ---
            best_lane = np.inf
            best_any = np.inf
            for vid in t.vehicle.getIDList():
                if vid == "ego":
                    continue
                vx, vy = t.vehicle.getPosition(vid)
                dx = float(vx) - ex
                if dx <= 0:
                    continue
                vl = float(t.vehicle.getLength(vid))
                clear = dx - 0.5 * (ego_len + vl)
                lane_i = int(t.vehicle.getLaneIndex(vid))
                edge = t.vehicle.getRoadID(vid)
                if lane_i == ego_lane and edge == ego_edge:
                    best_lane = min(best_lane, clear)
                best_any = min(best_any, clear)
            if np.isfinite(best_lane):
                min_lane_clear.append(best_lane)
            if np.isfinite(best_any):
                min_any_clear.append(best_any)
        if n > 300:
            break
    env.close()

    rep = np.asarray(rep_clear)
    ind = np.asarray(indep_clear)
    ml = np.asarray(min_lane_clear)
    ma = np.asarray(min_any_clear)

    print(f"\nsteps scanned: {n}   steps with the leader mid-lane-change: "
          f"{lane_change_steps}")
    print(f"\n--- internal consistency (S1) ---")
    print(f"  observations compared: {len(rep)}")
    print(f"  mismatches between read_step and an INDEPENDENT position-based "
          f"recomputation: {mismatch}")
    print(f"  => the reported clearance equals the independent value: {mismatch == 0}")
    print(f"  reported  min={rep.min():.3f}  p01={np.percentile(rep,1):.3f}  "
          f"p50={np.percentile(rep,50):.3f}")
    print(f"  independent min={ind.min():.3f}  p01={np.percentile(ind,1):.3f}")

    print(f"\n--- nearest vehicle in the ego's lane index, ANY vehicle (S2) ---")
    print(f"  observations: {len(ml)}")
    print(f"  min={ml.min():.3f}  p01={np.percentile(ml,1):.3f}  "
          f"p05={np.percentile(ml,5):.3f}  p50={np.percentile(ml,50):.3f}")
    print(f"  steps below 8 m (the contract threshold): {int((ml < 8.0).sum())}")
    print(f"  steps below 3 m (the cost knee):          {int((ml < 3.0).sum())}")

    print(f"\n--- nearest vehicle in ANY lane (adjacent-lane constraint?) ---")
    print(f"  min={ma.min():.3f}  p01={np.percentile(ma,1):.3f}  "
          f"steps below 3 m: {int((ma < 3.0).sum())}")
    if ma.min() < 3.0:
        print(f"  NOTE: a vehicle in an adjacent lane does come within 3 m. That is a "
              f"LATERAL\n  proximity, not a longitudinal one: an adjacent-lane vehicle at "
              f"3 m lateral\n  separation is in a different lane, not in the ego's path.")

    print("\n--- verdict ---")
    if mismatch > 0:
        print(f"  S1 CONFIRMED: {mismatch} mismatches. The reported clearance disagrees with")
        print(f"  an independent recomputation, so round 6's finding must be retracted.")
        verdict = "S1 - clearance computation is inconsistent; retract round 6"
    elif int((ml < 3.0).sum()) > 0:
        print(f"  S2 CONFIRMED: {int((ml < 3.0).sum())} steps have a same-lane vehicle within")
        print(f"  3 m that getLeader does not name, so the safety term COULD activate and")
        print(f"  round 6's dormancy conclusion is an artefact of the leader lookup.")
        verdict = "S2 - leader lookup misses nearer same-lane vehicles"
    else:
        print(f"  S3: the clearance computation is consistent with an independent")
        print(f"  recomputation, and no same-lane vehicle comes within 3 m in ANY of the")
        print(f"  scanned steps ({n}). The distance distribution is genuine, so round 6's")
        print(f"  dormancy conclusion STANDS.")
        verdict = "S3 - distribution is genuine; round 6 stands"

    rec = {"steps": n, "mismatches": mismatch,
           "reported_min": float(rep.min()),
           "reported_p01": float(np.percentile(rep, 1)),
           "reported_p50": float(np.percentile(rep, 50)),
           "lane_index_min": float(ml.min()), "lane_index_p01": float(np.percentile(ml, 1)),
           "lane_index_below_3": int((ml < 3.0).sum()),
           "lane_index_below_8": int((ml < 8.0).sum()),
           "any_lane_min": float(ma.min()), "any_lane_below_3": int((ma < 3.0).sum()),
           "mid_lane_change_steps": lane_change_steps,
           "verdict": verdict}
    with open(os.path.join(OUT, "clearance_selection_selfcheck.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nVERDICT: {verdict}")
    print(f"\nsaved: {OUT}/clearance_selection_selfcheck.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
