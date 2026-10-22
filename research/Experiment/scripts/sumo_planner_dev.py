"""SUMO 下使用实际 planner 的开发验证（正式前检查 B，§4）。

- 用 toy 开发流训练一个 WM（obs 布局/语义与 SUMO 一致；正式运行改用真实 SUMO 流），
- 在 SUMO 场景中运行真正规划闭环（LC_MODE=512）：逐步记录请求/实际加速度、候选代价、
  所选候选、关键间隙/速度、合流状态与终止原因、安全与残差。
- 做一次受控模型输出干预，验证 planner 确实使用预测（不要求它总改变动作）。
- 不设"A 成功/B 失败"为 gate：只要求 A/B 在相同前缀下他车响应可测地不同、且两种情境下
  存在可行驾驶行为。

输出：results/sumo_planner_dev.csv。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                     # noqa: E402
from src.env.toy_env import (RampMergeEnv, InitCondition, OBS_DIM, ACT_DIM,  # noqa: E402
                             I_XT, I_XL, I_VE, I_VT, I_VL, I_INTENT, I_LE,
                             collection_policy)
from src.model.world_model import WorldModel                       # noqa: E402
from src.model.planner import Planner                              # noqa: E402
from src.training.trainer import collect_phase, pretrain_m0, train_arm  # noqa: E402


class _BiasedModel:
    """干预用模型：在每一步 transition 的 v_trail/v_lead 学习维预测上（运动学覆盖前）加偏置，
    使 gap_trail/gap_lead 经由运动学随之改变，从而真正进入规划代价。
    （不能只给最终轨迹的 v 列加偏置——代价只依赖 gap，而 gap 已在 rollout 内部用运动学算好。）"""

    def __init__(self, model: WorldModel, bias: tuple):
        self._m = model
        self._bias = bias

    def encode_history(self, *a, **k):
        return self._m.encode_history(*a, **k)

    def rollout(self, obs0, actions, h0=None):
        import torch
        m = self._m
        m.eval()
        obs = np.asarray(obs0, dtype=np.float32)
        act = np.asarray(actions, dtype=np.float32)
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs[None]; act = act[None]
        B = obs.shape[0]
        h = torch.zeros(B, m.hidden) if h0 is None else h0.to(torch.float32).expand(B, -1).contiguous().clone()
        obs_t = torch.as_tensor(obs); act_t = torch.as_tensor(act)
        preds = [obs]
        for t in range(act_t.shape[1]):
            h, mean_n, logstd = m.forward(h, obs_t, act_t[:, t])
            mean_raw = m._denorm(mean_n).clone()
            mean_raw[:, I_VT] += self._bias[0]   # 学习维干预（运动学前）
            mean_raw[:, I_VL] += self._bias[1]
            if m.ego_kinematic:
                mean_raw = m._apply_kinematics(obs_t, mean_raw, act_t[:, t])
            mean_raw = m._apply_flags(obs_t, mean_raw)
            obs_t = mean_raw
            preds.append(obs_t.detach().cpu().numpy())
        out = np.stack(preds, axis=1)
        return out[0] if squeeze else out


def _train_toy_model(cfg, seed):
    env = RampMergeEnv(max_steps=cfg.env.max_episode_steps)
    rng = np.random.default_rng(seed)
    stream = [collect_phase(env, r, 800, rng, cfg.env.max_episode_steps) for r in ("A", "B")]
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    torch = __import__("torch")
    torch.manual_seed(seed)
    pretrained = pretrain_m0(model, stream[0], cfg, seed)
    ckpts, _ = train_arm("sequential", model, stream, cfg, seed, pretrained=pretrained)
    model.load_state_dict(ckpts[-1]); model.eval()
    return model


def _closed_loop(env, model, planner, regime, init, max_steps=150, history_steps=10):
    obs = env.reset(regime, init)
    obs_hist = [obs.copy()]
    act_hist = []
    rows = []
    for t in range(max_steps):
        h = model.encode_history(np.array(obs_hist[-history_steps - 1:], dtype=np.float32),
                                 np.array(act_hist[-history_steps:], dtype=np.float32))
        idx, costs = planner.plan(model, obs, h=h)
        a = planner.candidates[idx]
        top3 = np.argsort(costs)[:3]
        obs, done, info = env.step(a)
        # 本步实际加速度：从审计残差最后一个元素反推
        resid = env.audit.accel_residuals[-1] if env.audit.accel_residuals else float("nan")
        rows.append({
            "regime": regime, "t": t,
            "gap_trail": round(float(obs[I_XT]), 3), "gap_lead": round(float(obs[I_XL]), 3),
            "v_e": round(float(obs[I_VE]), 3), "v_trail": round(float(obs[I_VT]), 3),
            "intent": int(obs[I_INTENT]), "l_e": int(obs[I_LE]),
            "chosen_candidate": int(idx), "chosen_action": round(a, 3),
            "top3_candidates": top3.tolist(),
            "top3_costs": [round(float(c), 3) for c in costs[top3]],
            "cost_spread": round(float(np.max(costs) - np.min(costs)), 3),
            "request_accel": round(a, 3), "actual_accel": round(float(a + resid), 3),
            "residual": round(float(resid), 4),
        })
        obs_hist.append(obs.copy()); act_hist.append(a)
        if done:
            break
    audit = env.audit
    return rows, info, {
        "collisions": audit.collisions, "teleports_or_removals": audit.teleports_or_removals,
        "mean_abs_accel_residual": round(float(audit.mean_abs_accel_residual), 4),
        "max_abs_accel_residual": round(float(audit.max_abs_accel_residual), 4),
        "executed_as_planned": audit.executed_as_planned,
        "commands_constrained": audit.commands_constrained,
        "commands_rejected": audit.commands_rejected,
    }


def main():
    cfg = Config.from_yaml(ROOT / "config" / "default.yaml")
    cfg.model.hidden = 32
    cfg.training.updates_per_phase = 80
    seed = 0
    model = _train_toy_model(cfg, seed)

    from src.env.sumo_scenario import SumoRampMerge, HAVE_SUMO
    if not HAVE_SUMO:
        print("SKIP: 未安装 SUMO/traci"); return
    env = SumoRampMerge.from_defaults("A")
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)

    inits = [
        ("g18_rs-2", InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0)),
        ("g22_rs-1", InitCondition(initial_gap=22.0, relative_speed=-1.0, main_speed=14.0, seed=1)),
    ]
    csv_rows = []
    summary = []
    for regime in ("A", "B"):
        for name, init in inits:
            rows, info, safety = _closed_loop(env, model, planner, regime, init)
            for r in rows:
                r["init"] = name
                csv_rows.append(r)
            summary.append({
                "init": name, "regime": regime, "termination": {k: info.get(k) for k in
                    ("merged", "collision", "tailgate", "timeout")},
                "safety": safety,
                "n_steps": len(rows),
            })

    # 模型干预检查：在真实决策点（intent=1）上给 v_trail/v_lead 加偏置，检查 planner 是否用预测。
    from src.eval.ranking_diagnostic import collect_decision_points
    dps = collect_decision_points(env, "A", cfg, seed, n_states=2, max_episodes=120)
    intervention = []
    for dp in dps:
        h = model.encode_history(dp.obs_hist, dp.act_hist)
        idx0, c0 = planner.plan(model, dp.obs, h=h)
        for bias in ((+1.0, +1.0), (+5.0, +5.0)):
            idxb, cb = planner.plan(_BiasedModel(model, bias), dp.obs, h=h)
            intervention.append({
                "intent": int(dp.obs[I_INTENT]),
                "bias_vt_vl": list(bias),
                "candidate_unchanged": int(idx0), "candidate_biased": int(idxb),
                "plan_changed": bool(idx0 != idxb),
                "action_changed": bool(not np.isclose(planner.candidates[idx0], planner.candidates[idxb])),
                "max_cost_delta": round(float(np.max(np.abs(c0 - cb))), 3),
            })

    out = ROOT / "results" / "sumo_planner_dev.csv"
    out.parent.mkdir(exist_ok=True)
    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"saved {out} ({len(csv_rows)} step rows)")
    for s in summary:
        print(f"  {s['init']}/{s['regime']}: term={s['termination']} safety={s['safety']} "
              f"steps={s['n_steps']}")
    for iv in intervention:
        print(f"  intervention intent={iv['intent']} bias={iv['bias_vt_vl']}: "
              f"candidate {iv['candidate_unchanged']} -> {iv['candidate_biased']} "
              f"(action_changed={iv['action_changed']}, max_cost_delta={iv['max_cost_delta']})")
    # 附带把干预结果写入 jsonl 供交付
    import json as _json
    with open(ROOT / "results" / "sumo_planner_dev_intervention.jsonl", "w", encoding="utf-8") as f:
        for iv in intervention:
            f.write(_json.dumps(iv, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
