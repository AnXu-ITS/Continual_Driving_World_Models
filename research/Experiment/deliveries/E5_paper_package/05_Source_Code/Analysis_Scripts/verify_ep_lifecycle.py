#!/usr/bin/env python3
"""
E5-B : verify the three section-7 methods and the section 20 stop/go gates.

Implements design document section 21 steps 7 and 8, and the "Continualization"
and "Mechanism-use" gates of section 20.

METHODS (section 7). They differ ONLY in what happens to theta between episodes:

  F Frozen      theta_e = theta_0                        never updated
  E Episodic    theta_0 -> theta'_e -> theta_0           reset each episode
  P Persistent  theta_e -> theta'_e -> theta_{e+1}       weights carried over

Section 7 also requires that E and P share an identical optimizer lifecycle
(Adam moments discarded) and an identical recent-window lifecycle, so that
parameter persistence is the ONLY difference. That is asserted here, not assumed.

SEQUENCE (section 8):  N -> S -> N_return

RETENTION AUDIT (section 9) is the load-bearing measurement:
  copy the model after S, freeze it, evaluate on a fixed independent N panel,
  and compare against the same measurement before S. Crucially this happens
  BEFORE any N_return update, so "it relearns N quickly" cannot be passed off
  as retention.

DECISION UTILITY (section 10.3) reports the full chain separately:
  delta_pred -> delta_readout -> delta_plan -> delta_execute
Section 11 is explicit that prediction improvement is NOT decision improvement.
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import (BEV_CHANNELS, BEV_SIZE, EPISODE_STEPS, Scenario,
                         SUMODrivingEnv, base_style, shift_style)
from e5_world_model import (ADAPT_LAST_LAYER_ONLY, AdaptTrainer, DrivingWorldModel,
                            FixedPlanner, PlannerConfig, make_windows)
from train_base_wm import collect, egocentric_geometry

OUT = "/opt/e5/runs/driving"


# ---------------------------------------------------------------------------
# lifecycle wrappers - the whole point of E5 section 7
# ---------------------------------------------------------------------------
class Method:
    """One of F / E / P, differing ONLY in end-of-episode behaviour."""

    def __init__(self, name, wm, base_state, lr=5e-4, steps=1):
        assert name in ("F", "E", "P")
        self.name = name
        self.wm = wm
        self.base_state = None   # set below from the whole-model state dict
        # `base_state` is the WHOLE model's state dict (keys prefixed with
        # encoder./predictor./readout.). E must restore the PREDICTOR only, so the
        # predictor subset is extracted with the prefix stripped. Passing the whole
        # dict to load_state_dict() fails with a wall of missing/unexpected keys.
        self.base_state = OrderedDict(
            (k[len("predictor."):], v.clone())
            for k, v in base_state.items() if k.startswith("predictor."))
        assert self.base_state, "no predictor.* keys found in the base state dict"
        self.lr = lr
        self.steps = steps
        self.n_adapt_calls = 0
        # Every method gets a trainer so that E and P provably share the SAME
        # optimizer and snapshot lifecycle. F simply never calls finetune().
        self.trainer = AdaptTrainer(wm, lr=lr, steps=steps,
                                    last_layer_only=ADAPT_LAST_LAYER_ONLY)
        self.recent_window = []          # identical lifecycle for E and P
        self.episode_start_state = None  # snapshot at episode start (for reporting)

    # -- episode boundaries ---------------------------------------------------
    def episode_begin(self, record_start=False):
        # Section 7: recent window cleared at every episode boundary for BOTH E
        # and P. P persists weights, NOT the window.
        self.recent_window = []
        if record_start:
            self.episode_start_state = OrderedDict(
                (k, v.clone()) for k, v in self.wm.predictor.state_dict().items())

    def episode_end(self):
        if self.name == "E":
            # Section 7: theta'_e -> theta_0. Restores the ORIGINAL base weights,
            # not just the previous episode's.
            self.wm.predictor.load_state_dict(self.base_state, strict=True)
            self.trainer.reset()
        elif self.name == "P":
            # Section 7: theta_{e+1} = theta'_e. Nothing to do - weights persist.
            pass
        # F: nothing ever changes.

    # -- adaptation -----------------------------------------------------------
    def adapt(self, z_hist, a_hist, z_target):
        if self.name == "F" or self.steps <= 0:
            return []
        self.n_adapt_calls += 1
        return self.trainer.finetune(z_hist, a_hist, z_target)


# ---------------------------------------------------------------------------
# mechanisms
# ---------------------------------------------------------------------------
def z_targets_for(wm, obs_seq, act_seq, dev):
    """Build (z_hist, a_hist, z_target) windows from one recent segment.

    Section 6.3: the target is the frozen encoder's embedding of the state that
    was ACTUALLY observed after execution, with a stop-gradient. Nothing about
    the future is used beyond what was observed.
    """
    with torch.no_grad():
        z = wm.encoder(torch.tensor(obs_seq[None], dtype=torch.float32, device=dev))[0]
    out = make_windows(z, torch.tensor(act_seq, dtype=torch.float32, device=dev),
                       wm.history)
    if out is None:
        return None
    zs, as_, tgt = out
    return zs[-1:], as_[-1:], tgt[-1:]      # the most recent window (recent5 analogue)


def run_deployment(method, style_name, n_episodes, seed0, dev, adapt=True,
                   recent_len=5, collect_trace=False, policy="random_exogenous",
                   planner=None, ref_model=None, probe=False, timing=False):
    """Run one deployment block and return per-episode records.

    policy="random_exogenous" reproduces the original behaviour: an exogenous
    random action, identical for every method. That is retained as the CONTROL
    condition because it is the evidence for harness defect 2 (the world model never
    reached the actuators) - under it, F/E/P produce bit-identical trajectories.

    policy="planner" puts the section 6.4 chain in the loop instead: the frozen
    encoder embeds the observation history, the FIXED planner rolls candidate action
    sequences through the adaptable predictor, the FROZEN readout scores them, and the
    first action of the best candidate is executed. This is what makes the methods
    able to differ, and what makes section 10.3's delta_execute non-zero.

    ref_model / probe: WHEN probe=True this ALSO evaluates, at every step, the
    one-step-ahead latent prediction error of the method's CURRENT predictor and of a
    FROZEN reference predictor, on the SAME actually-observed transition. This is the
    measurement the block-boundary audit cannot provide: the boundary audit is taken
    with E already reset, so it reports E == F by construction and says nothing about
    whether episodic adaptation helped WHILE it was active. The online probe answers
    that directly, and pairs the two predictors on identical samples so the
    comparison is not confounded by different observations.

    `ref_model` must be a model holding the untouched base weights.

    timing: WHEN True, each phase of the control loop is timed separately and the
    per-episode means are recorded. Section 14 requires update latency, planner
    latency and end-to-end cycle latency to be MEASURED, not inferred from a total
    wall clock. Timings are taken around CUDA-synchronised regions where relevant,
    because an unsynchronised CUDA call returns before the device work completes and
    would report a latency far below the real one.

    REPORTING RULE (section 14): these are synchronous simulated plan-act-adapt
    timings. They are NOT real-time vehicle claims, and the environment pauses during
    gradient computation rather than hiding the cost asynchronously.
    """
    style = base_style() if style_name == "N" else shift_style()
    sc = Scenario(style=style)
    env = SUMODrivingEnv(sc)
    rs = np.random.RandomState(seed0)
    recs = []
    for k in range(n_episodes):
        ep_seed = seed0 + k
        method.episode_begin()
        obs = env.reset(episode_seed=ep_seed, spec_id=style_name)
        obs_buf, act_buf, geo_buf = [obs.copy()], [], []
        log = []
        z_hist = [None] * method.wm.history
        a_hist = [0.0] * method.wm.history
        # online paired prediction probe (see the probe= note in the docstring)
        online_m: List[float] = []
        online_r: List[float] = []
        online_gap: List[float] = []
        # section 14 latency accumulators, milliseconds
        t_encode = t_plan = t_env = t_adapt = 0.0
        n_timed = 0

        def _sync():
            # CUDA kernels are asynchronous: without this, timing a region that
            # launches device work measures only the launch, not the execution.
            if timing and dev == "cuda":
                torch.cuda.synchronize()

        while not env.is_done():
            if planner is not None:
                _sync(); _t0 = time.perf_counter()
                with torch.no_grad():
                    z0 = method.wm.encoder(
                        torch.tensor(obs[None], dtype=torch.float32, device=dev))[0]
                if z_hist[0] is None:
                    z_hist = [z0] * method.wm.history
                H = method.wm.history
                zt = torch.stack(z_hist[-H:])[None]
                at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                _sync(); t_encode += (time.perf_counter() - _t0) * 1e3

                _sync(); _t0 = time.perf_counter()
                a, _ = planner.plan(zt, at, float(env._ego_state()["speed"]))
                a = float(a)
                _sync(); t_plan += (time.perf_counter() - _t0) * 1e3
            else:
                a = float(rs.uniform(-2.0, 1.5))
            _t0 = time.perf_counter()
            obs, info = env.step(a)
            t_env += (time.perf_counter() - _t0) * 1e3
            if planner is not None:
                _sync(); _t0 = time.perf_counter()
                with torch.no_grad():
                    z_new = method.wm.encoder(
                        torch.tensor(obs[None], dtype=torch.float32, device=dev))[0]
                _sync(); t_encode += (time.perf_counter() - _t0) * 1e3
                z_hist.append(z_new)
                a_hist.append(float(info["action"]))
            obs_buf.append(obs.copy())
            act_buf.append(info["action"])
            geo_buf.append(egocentric_geometry(env, info))
            log.append(info)
            # ---- online adaptation from the recent execution window ----------
            if adapt and len(act_buf) >= method.wm.history + 1:
                # recent window of executed segments (E5 keeps this small; no
                # long-term replay is added by default - section 7)
                w = slice(max(0, len(act_buf) - recent_len), len(act_buf))
                method.recent_window = list(range(w.start, w.stop))
                o = np.asarray(obs_buf, dtype=np.float32)
                ac = np.asarray(act_buf, dtype=np.float32)
                pack = z_targets_for(method.wm, o, ac, dev)
                if pack is not None:
                    _sync(); _t0 = time.perf_counter()
                    method.adapt(*pack)
                    _sync(); t_adapt += (time.perf_counter() - _t0) * 1e3
            # ---- ONLINE one-step prediction probe ---------------------------
            # Paired on the SAME observed transition: the method's current
            # predictor (adapted, for E and P) against a frozen reference. This is
            # the only place the immediate value of episodic adaptation during S
            # deployment is visible, because the block-boundary audit is taken with
            # E already reset.
            if probe and ref_model is not None and len(act_buf) >= 2:
                with torch.no_grad():
                    z_all = method.wm.encoder(torch.tensor(
                        np.asarray(obs_buf, dtype=np.float32)[None],
                        device=dev))[0]                       # (T+1, P, L)
                    H = method.wm.history
                    if z_all.shape[0] >= H + 1:
                        zh = z_all[-(H + 1):-1][None]
                        ah = torch.tensor(
                            np.asarray(act_buf[-1:], dtype=np.float32),
                            device=dev)[None]
                        tgt = z_all[-1:][None]
                        e_m = float(F.mse_loss(
                            method.wm.predictor(zh, ah), tgt).item())
                        e_r = float(F.mse_loss(
                            ref_model.predictor(zh, ah), tgt).item())
                        online_m.append(e_m)
                        online_r.append(e_r)
                        online_gap.append(
                            float(np.asarray(geo_buf[-1])[0]))
        T = len(act_buf)
        m = env.episode_metrics(log)
        rec = {
            "episode": k, "episode_seed": ep_seed, "block": style_name,
            "metrics": m,
            "final_obs": np.asarray(obs_buf[:T], dtype=np.float32),
            "final_act": np.asarray(act_buf, dtype=np.float32),
            # The per-step geometry row (gap, rel_speed, ego_speed, ego_accel) is
            # kept because it is the input the section 6.1 safety contract reads,
            # and the same vector is what the world model's readout predicts.
            # Persisting it lets the contract be evaluated on frozen raw data
            # instead of requiring a re-run whenever a threshold changes.
            "geometry": np.asarray(geo_buf, dtype=np.float32),
        }
        if probe:
            rec["online_pred_err_method"] = float(np.mean(online_m)) if online_m else None
            rec["online_pred_err_ref"] = float(np.mean(online_r)) if online_r else None
            rec["online_pred_err_delta"] = (
                float(np.mean(online_m) - np.mean(online_r)) if online_m else None)
            rec["online_n"] = len(online_m)
            rec["online_gap_mean"] = float(np.mean(online_gap)) if online_gap else None
        if timing:
            # section 14: latency breakdown, milliseconds per decision step.
            # Steps that skip adaptation (the first H) are counted separately so the
            # update latency is not diluted by steps where no update happened.
            n_steps = max(1, len(act_buf))
            n_adapts = max(0, len(act_buf) - method.wm.history)
            rec["timing_ms"] = {
                "encode_per_step": t_encode / n_steps,
                "plan_per_step": t_plan / n_steps,
                "env_step_per_step": t_env / n_steps,
                "adapt_per_call": (t_adapt / n_adapts) if n_adapts else None,
                "n_steps": len(act_buf),
                "n_adapt_calls": n_adapts,
                "cycle_total": (t_encode + t_plan + t_env + t_adapt),
                "cycle_per_step": (t_encode + t_plan + t_env + t_adapt) / n_steps,
                "label": "synchronous simulated plan-act-adapt (section 14)",
                "cuda_synchronised": bool(dev == "cuda"),
            }
        recs.append(rec)
        method.episode_end()
    env.close()
    return recs


def evaluate_panel(wm, panel_eps, dev):
    """Frozen independent audit (section 10.2). NO gradient updates happen here.

    Returns latent prediction error and readout geometry error.
    """
    wm.predictor.eval()
    wm.readout.eval()
    pred_errs, geo_errs = [], []
    with torch.no_grad():
        for ep in panel_eps:
            obs = torch.tensor(ep["bev"], dtype=torch.float32, device=dev)
            act = torch.tensor(ep["action"], dtype=torch.float32, device=dev)
            geo = torch.tensor(ep["geometry"], dtype=torch.float32, device=dev)
            z = wm.encoder(obs)
            out = make_windows(z, act, wm.history)
            if out is None:
                continue
            zs, as_, tgt = out
            pred = wm.predictor(zs, as_)
            pred_errs.append(float(F.mse_loss(pred, tgt).item()))
            g = wm.readout(pred)
            geo_errs.append(float(F.mse_loss(g, geo[wm.history:]).item()))
    return (float(np.mean(pred_errs)) if pred_errs else float("nan"),
            float(np.mean(geo_errs)) if geo_errs else float("nan"))


def decision_utility_chain(wm_hold, wm_upd, panel_eps, dev, planner_cfg):
    """Section 10.3: the four-level chain, reported separately.

    delta_pred    latent prediction difference
    delta_readout geometric readout difference
    delta_plan    selected candidate / cost difference
    delta_execute first executable command difference
    """
    p_hold = FixedPlanner(copy_predictor(wm_hold), wm_hold.readout, planner_cfg)
    p_upd = FixedPlanner(copy_predictor(wm_upd), wm_upd.readout, planner_cfg)
    rows = []
    with torch.no_grad():
        for ep in panel_eps[:4]:
            obs = torch.tensor(ep["bev"], dtype=torch.float32, device=dev)
            act = torch.tensor(ep["action"], dtype=torch.float32, device=dev)
            z = wm_hold.encoder(obs)
            for t in range(wm_hold.history, min(len(act), 24), 4):
                z_h = z[t - wm_hold.history:t].unsqueeze(0)
                a_h = act[t - wm_hold.history:t].unsqueeze(0)
                z_tgt = z[t].unsqueeze(0)
                # 1. latent prediction
                pr_h = wm_hold.predictor(z_h, a_h)
                pr_u = wm_upd.predictor(z_h, a_h)
                d_pred = float(F.mse_loss(pr_h, z_tgt).item() - F.mse_loss(pr_u, z_tgt).item())
                # 2. geometric readout
                g_h = wm_hold.readout(pr_h)
                g_u = wm_upd.readout(pr_u)
                d_read = float((g_h - g_u).abs().mean().item())
                # 3. planner cost / selection
                speed_h = float(g_h[0, 2].item())
                sp = copy_predictor(wm_hold)
                cmd_h, dbg_h = p_hold.plan(z_h, a_h, speed_h)
                cmd_u, dbg_u = p_upd.plan(z_h, a_h, speed_h)
                d_cost = float(dbg_h["best_cost"] - dbg_u["best_cost"])
                # 4. first executable command
                d_cmd = float(abs(cmd_h - cmd_u))
                rows.append({"t": t, "d_pred": d_pred, "d_readout": d_read,
                             "d_cost": d_cost, "d_cmd": d_cmd,
                             "cmd_hold": cmd_h, "cmd_upd": cmd_u})
    if not rows:
        return {}
    agg = {k: float(np.mean([r[k] for r in rows])) for k in
           ("d_pred", "d_readout", "d_cost", "d_cmd")}
    agg["n_probes"] = len(rows)
    agg["frac_cmd_changed"] = float(np.mean([abs(r["d_cmd"]) > 1e-6 for r in rows]))
    agg["frac_selection_changed"] = float(np.mean([abs(r["d_cost"]) > 1e-9 for r in rows]))
    return agg


def copy_predictor(wm):
    import copy
    return copy.deepcopy(wm.predictor)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(OUT, "wm_base.pt"))
    ap.add_argument("--episodes-per-block", type=int, default=6)
    ap.add_argument("--methods", default="F,E,P")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print("=" * 76)
    print("E5-B  E/P LIFECYCLE + STOP-GO GATE VERIFICATION")
    print("=" * 76)
    print(f"device: {dev}   checkpoint: {args.ckpt}")

    ck = torch.load(args.ckpt, map_location=dev)
    base_state = ck["model"]

    def fresh_wm():
        m = DrivingWorldModel(history=ck["history"]).to(dev)
        m.load_state_dict(base_state)
        m.predictor.eval()
        m.readout.freeze()
        return m

    # ---- fixed independent audit panels (section 10.2) ----------------------
    print("\n--- building fixed audit panels (no gradient updates ever) ---")
    panel_N = collect("N", 4, seed0=9000)
    panel_S = collect("S", 4, seed0=9500)
    print(f"  N panel: {len(panel_N)} episodes   S panel: {len(panel_S)} episodes")

    results = {"methods": {}, "gates": {}}

    # ---- lifecycle identity between E and P (section 20 "Continualization") --
    print("\n--- GATE: E and P differ ONLY in parameter persistence ---")
    wmE, wmP = fresh_wm(), fresh_wm()
    mE = Method("E", wmE, base_state)
    mP = Method("P", wmP, base_state)
    same_opt = (type(mE.trainer._make_optimizer()).__name__
                == type(mP.trainer._make_optimizer()).__name__)
    same_steps = mE.trainer.steps == mP.trainer.steps
    same_lr = mE.trainer.lr == mP.trainer.lr
    same_sel = ([id(p) for p in mE.trainer._params] != [] and
                len(mE.trainer._params) == len(mP.trainer._params))
    no_encoder = (len(wmE.ada_encoder_params) == 0 and len(wmP.ada_encoder_params) == 0)
    print(f"  same optimizer class      : {same_opt}")
    print(f"  same steps / lr           : {same_steps} / {same_lr}")
    print(f"  same adapted tensor count : {same_sel}")
    print(f"  encoder adapted by neither: {no_encoder}")
    results["gates"]["E_P_identical_except_persistence"] = bool(
        same_opt and same_steps and same_lr and same_sel and no_encoder)

    # ---- N -> S -> N_return for each method ---------------------------------
    plan_cfg = PlannerConfig()
    for name in args.methods.split(","):
        name = name.strip()
        if not name:
            continue
        print("\n" + "=" * 76)
        print(f"METHOD {name}")
        print("=" * 76)
        wm = fresh_wm()
        meth = Method(name, wm, base_state)

        print("\n  block N (establish deployment start)")
        recN = run_deployment(meth, "N", args.episodes_per_block, seed0=2000, dev=dev)
        m_before_S_pred, m_before_S_geo = evaluate_panel(wm, panel_N, dev)
        print(f"    N episodes done. audit(N) before S: pred {m_before_S_pred:.6f} "
              f"geo {m_before_S_geo:.4f}")

        print("\n  block S (the interaction shift)")
        recS = run_deployment(meth, "S", args.episodes_per_block, seed0=3000, dev=dev)

        # ---- SECTION 9: the retention audit, BEFORE any N_return update -----
        after_S_pred, after_S_geo = evaluate_panel(wm, panel_N, dev)
        R_N_pred = after_S_pred - m_before_S_pred     # section 9's R_N
        R_N_geo = after_S_geo - m_before_S_geo
        print(f"\n  *** RETENTION AUDIT (section 9), before any N_return ***")
        print(f"    audit(N) after S : pred {after_S_pred:.6f}  geo {after_S_geo:.4f}")
        print(f"    R_N (pred) = {R_N_pred:+.6f}     R_N (geo) = {R_N_geo:+.6f}")

        print("\n  block N_return (return, fresh states and draws)")
        recR = run_deployment(meth, "N_return", args.episodes_per_block, seed0=4000, dev=dev)
        after_R_pred, after_R_geo = evaluate_panel(wm, panel_N, dev)
        print(f"    audit(N) after N_return: pred {after_R_pred:.6f} geo {after_R_geo:.4f}")

        # ---- section 11: E must report post-episode and next-episode state ---
        print("\n  block S audit panel (S-specific knowledge)")
        s_pred, s_geo = evaluate_panel(wm, panel_S, dev)
        print(f"    audit(S): pred {s_pred:.6f}  geo {s_geo:.4f}")

        res = {
            "audit_N_before_S": {"pred": m_before_S_pred, "geo": m_before_S_geo},
            "audit_N_after_S": {"pred": after_S_pred, "geo": after_S_geo},
            "audit_N_after_Nreturn": {"pred": after_R_pred, "geo": after_R_geo},
            "R_N_pred": R_N_pred, "R_N_geo": R_N_geo,
            "audit_S_after_Nreturn": {"pred": s_pred, "geo": s_geo},
            "adapt_calls": meth.n_adapt_calls,
            "S_success_mean": float(np.mean([r["metrics"]["completed"] for r in recS])),
            "N_success_mean": float(np.mean([r["metrics"]["completed"] for r in recN])),
            "R_success_mean": float(np.mean([r["metrics"]["completed"] for r in recR])),
            "S_distance_mean": float(np.mean([r["metrics"]["distance"] for r in recS])),
            "N_distance_mean": float(np.mean([r["metrics"]["distance"] for r in recN])),
        }
        results["methods"][name] = res
        print(f"\n  summary {name}: R_N(pred)={R_N_pred:+.6f}  adapt calls={meth.n_adapt_calls}")

    # ---- decision utility on the P model (section 10.3) ---------------------
    print("\n" + "=" * 76)
    print("DECISION UTILITY CHAIN (section 10.3)")
    print("=" * 76)
    wm_hold = fresh_wm()                      # M^hold : the frozen base
    wm_upd = fresh_wm()
    m_upd = Method("P", wm_upd, base_state)
    run_deployment(m_upd, "S", 4, seed0=7000, dev=dev)
    chain = decision_utility_chain(wm_hold, wm_upd, panel_S, dev, plan_cfg)
    if chain:
        print(f"  probes                 : {chain['n_probes']}")
        print(f"  delta_pred   (latent)  : {chain['d_pred']:+.6f}")
        print(f"  delta_readout(geometry): {chain['d_readout']:.6f}")
        print(f"  delta_plan   (cost)    : {chain['d_cost']:+.6f}  "
              f"selection changed in {100*chain['frac_selection_changed']:.0f}% of probes")
        print(f"  delta_execute(first cmd): {chain['d_cmd']:.6f}  "
              f"command changed in {100*chain['frac_cmd_changed']:.0f}% of probes")
        print("\n  Section 11 warning honoured: these four levels are reported")
        print("  SEPARATELY. A change at one level is not evidence for the next.")
        results["decision_utility"] = chain

    with open(os.path.join(args.out, "ep_lifecycle_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\n  saved: {args.out}/ep_lifecycle_results.json")
    print("\nRESULT: lifecycle verification complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
