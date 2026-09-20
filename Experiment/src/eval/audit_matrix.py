"""Checkpoint/regime audit with episode-equal E_gap and reconstructible rows."""
from __future__ import annotations
from collections import deque, defaultdict
from dataclasses import dataclass, asdict
import numpy as np
import torch
import time
from ..env.toy_env import InitCondition, DT
from ..model.world_model import conditional_nll, free_roll_error
from ..model.buffer import to_masked_batch
from ..training.data import collect_transitions, group_by_episode, transitions_to_segments
from ..run_io import derived_seed, digest

@dataclass
class AuditResult:
    order: list
    E: np.ndarray
    E_free: np.ndarray
    S: np.ndarray
    S_violation: np.ndarray
    S_timeout: np.ndarray
    n_episodes: int
    E_gap: np.ndarray

def _nll_on_heldout(model, segs, history_steps):
    if not segs:
        return float("nan")
    obs, act, mask = to_masked_batch(segs)
    with torch.no_grad():
        return float(conditional_nll(model, torch.as_tensor(obs, dtype=torch.float32),
                     torch.as_tensor(act, dtype=torch.float32), burn_in=history_steps,
                     valid_mask=mask).item())

def make_panels(env, cfg, seed, record=None, namespace="eval"):
    panels = {}
    for regime in ("A", "B"):
        rng = np.random.default_rng(derived_seed(seed, namespace, "prediction", regime))
        transitions = collect_transitions(env, regime, 0, rng, env.max_steps,
            episode_namespace=f"{namespace}/{seed}/prediction/{regime}",
            n_episodes=cfg.eval.n_prediction_episodes_per_regime,
            record=(lambda table, row: record(table, {"data_role": "prediction_test", **row})) if record else None)
        rng = np.random.default_rng(derived_seed(seed, namespace, "closed_loop", regime))
        inits = [InitCondition(initial_gap=float(rng.uniform(12, 22)), relative_speed=float(rng.uniform(-3, 0)),
                              main_speed=float(rng.uniform(12, 16)), seed=int(rng.integers(0, 2**31 - 1)))
                 for _ in range(cfg.eval.n_test_episodes_per_regime)]
        ids = [f"{namespace}/{seed}/closed_loop/{regime}/{i}" for i in range(len(inits))]
        if record:
            for eid, init in zip(ids, inits):
                record("episodes_manifest", {"episode_id": eid, "regime": regime,
                       "data_role": "closed_loop_test", "init": asdict(init)})
        panels[regime] = {"episodes": group_by_episode(transitions), "inits": inits, "ids": ids,
            "content_hash": digest({"transitions": transitions, "inits": inits})}
    return panels

def predictive_rows(model, episodes, cfg):
    """Fixed origins, genuine bounded history, no post-terminal targets."""
    for ep in episodes:
        obs = np.stack([ep[0].obs] + [t.next_obs for t in ep])
        actions = np.array([[t.action] for t in ep], dtype=np.float32)
        for origin in range(0, len(ep), cfg.eval.prediction_origin_stride):
            start = max(0, origin - cfg.env.history_steps)
            end = min(len(ep), origin + cfg.env.prediction_steps)
            error = free_roll_error(model, obs[start:origin + 1], actions[start:origin],
                                    actions[origin:end], obs[origin:end + 1])
            yield {"episode_id": str(ep[0].episode_id), "origin_step": origin,
                   "H_requested": cfg.env.prediction_steps, "H_valid": error["H"],
                   "history_valid": origin - start, "E_gap": error["gap_mae"],
                   "intent_seen_in_history": bool(np.any(obs[start:origin + 1, 7] > 0.5)),
                   "trail_gap_mae": error["trail_gap_mae"], "lead_gap_mae": error["lead_gap_mae"],
                   "speed_gap_rmse_aux": error["rmse"], "mixed_rmse_aux": error["rmse_mean"],
                   "mask_reason": "episode_end" if end - origin < cfg.env.prediction_steps else "full",
                   "gap_definition": "longitudinal_position_difference", "unit": "meter"}

def episode_equal_mean(rows, key):
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row["episode_id"]].append(row[key])
    return float(np.mean([np.mean(v) for v in by_episode.values()])) if by_episode else float("nan")

def closed_loop_episode(model, planner, env, regime, init, history_steps, step_record=None):
    obs_hist, act_hist = deque(maxlen=history_steps + 1), deque(maxlen=history_steps)
    obs = env.reset(regime, init)
    obs_hist.append(obs.copy())
    info = {}
    planner_wall=0.0;step_wall=0.0
    for t in range(env.max_steps):
        acts = np.asarray(act_hist, dtype=np.float32).reshape(-1, 1)
        started=time.perf_counter()
        h = model.encode_history(np.asarray(obs_hist, dtype=np.float32), acts)
        best, costs = planner.plan(model, obs, h=h)
        command = float(planner.candidates[best])
        planner_wall+=time.perf_counter()-started
        started=time.perf_counter()
        next_obs, done, info = env.step(command)
        step_wall+=time.perf_counter()-started
        if step_record:
            step_record({"step": t, "obs": obs, "candidate_id": best, "predicted_costs": costs,
                         "action_requested": command, "next_obs": next_obs, "info": info})
        act_hist.append(command)
        obs_hist.append(next_obs.copy())
        obs = next_obs
        if done:
            break
    result = {**info, "steps": t + 1, "elapsed_s": (t + 1) * getattr(env, "dt", DT),
              'history_encoding_and_planning_wall_seconds':planner_wall,'environment_step_wall_seconds':step_wall,
              "success": bool(info.get("merged") and not (info.get("collision") or info.get("tailgate") or info.get("abnormal_removal")))}
    if hasattr(env, "audit"):
        result["safety_audit"] = asdict(env.audit)
    return result

def compute_audit(checkpoints, order, model, planner, env, cfg, seed, panels=None, record=None, evaluation_cache=None):
    panels = panels or make_panels(env, cfg, seed, record)
    cache = evaluation_cache if evaluation_cache is not None else {}
    K = len(checkpoints)
    E, E_free, E_gap = [np.full((K, 2), np.nan) for _ in range(3)]
    S, violation, timeout = [np.zeros((K, 2)) for _ in range(3)]
    for k, checkpoint in enumerate(checkpoints):
        model.load_state_dict(checkpoint)
        model.eval()
        import hashlib
        hasher = hashlib.sha256()
        for name, tensor in sorted(checkpoint.items()):
            hasher.update(name.encode())
            hasher.update(tensor.detach().cpu().numpy().tobytes())
        model_hash = hasher.hexdigest()
        for j, regime in enumerate(("A", "B")):
            panel = panels[regime]
            cache_key = digest({"model": model_hash, "regime": regime,
                "config": asdict(cfg), "prediction_ids": [str(ep[0].episode_id) for ep in panel["episodes"]],
                "closed_ids": panel["ids"], "panel_content_hash": panel["content_hash"]})
            reused = cache_key in cache
            if not reused:
                started=time.perf_counter()
                nlls = []
                for ep in panel["episodes"]:
                    segs, _ = transitions_to_segments(ep, np.random.default_rng(0), cfg.training.seq_len)
                    nlls.append(_nll_on_heldout(model, segs, cfg.env.history_steps))
                rows = list(predictive_rows(model, panel["episodes"], cfg))
                if record:record('evaluation_resources',{'checkpoint':k,'eval_regime':regime,'evaluation_id':cache_key,'prediction_and_nll_wall_seconds':time.perf_counter()-started,'executed':True})
                results = []
                for eid, init in zip(panel["ids"], panel["inits"]):
                    context = {"checkpoint": k, "eval_regime": regime, "episode_id": eid,
                               "evaluation_id": cache_key}
                    step_record = (lambda row, ctx=context: record("closed_loop_steps", {**ctx, **row})) if record else None
                    results.append(closed_loop_episode(model, planner, env, regime, init,
                                                       cfg.env.history_steps, step_record))
                cache[cache_key] = (nlls, rows, results)
            nlls, rows, results = cache[cache_key]
            E[k, j] = np.mean(nlls)
            E_gap[k, j] = episode_equal_mean(rows, "E_gap")
            E_free[k, j] = episode_equal_mean(rows, "mixed_rmse_aux")
            if record:
                base = {"checkpoint": k, "eval_regime": regime,
                        "evaluation_id": cache_key, "evaluation_reused": reused}
                for row in rows:
                    record("predictive_origins", {**base, **row})
                for ep, nll in zip(panel["episodes"], nlls):
                    record("predictive_episode_nll", {**base,
                           "episode_id": str(ep[0].episode_id), "conditional_nll": nll})
                for eid, init, result in zip(panel["ids"], panel["inits"], results):
                    record("closed_loop_episodes", {**base, "episode_id": eid, "init": asdict(init), **result})
            S[k, j] = np.mean([r["success"] for r in results])
            violation[k, j] = np.mean([bool(r.get("collision") or r.get("tailgate") or r.get("abnormal_removal")) for r in results])
            timeout[k, j] = np.mean([bool(r.get("timeout")) for r in results])
    return AuditResult(list(order), E, E_free, S, violation, timeout,
                       cfg.eval.n_test_episodes_per_regime, E_gap)

def forgetting_drop_E(E):
    return E - E[0][np.newaxis, :]

def forgetting_drop_S(S):
    return S[0][np.newaxis, :] - S

