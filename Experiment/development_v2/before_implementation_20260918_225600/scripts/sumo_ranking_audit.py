"""SUMO 主检查点排序审计（正式前检查 B/§6）。

在少量真实 SUMO 决策点上，用主检查点(k_main=1)模型执行排序诊断，并导出：
- 相同前缀重放是否复现决策点观测（reset+step，不用 set_state/moveTo）。
- 候选顺序置换是否不变量（env_costs 一致）。
- 每个决策点的 R、所选候选、预测/真实代价、终止原因（统一终止代价规则）。
- 模型干预：给 v_trail/v_lead 加偏置看规划代价与所选候选是否变化（验证 planner 使用预测）。

输出：results/ranking_audit_dev.jsonl。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                     # noqa: E402
from src.env.toy_env import RampMergeEnv, OBS_DIM, ACT_DIM         # noqa: E402
from src.model.world_model import WorldModel                       # noqa: E402
from src.model.planner import Planner                              # noqa: E402
from src.training.trainer import collect_phase, pretrain_m0, train_arm  # noqa: E402
from src.eval.ranking_diagnostic import (collect_decision_points,   # noqa: E402
                                         evaluate_candidates)


class _BiasedModel:
    def __init__(self, model, bias):
        self._m = model; self._bias = bias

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
            mean_raw[:, 4] += self._bias[0]   # v_trail
            mean_raw[:, 6] += self._bias[1]   # v_lead
            if m.ego_kinematic:
                mean_raw = m._apply_kinematics(obs_t, mean_raw, act_t[:, t])
            mean_raw = m._apply_flags(obs_t, mean_raw)
            obs_t = mean_raw
            preds.append(obs_t.detach().cpu().numpy())
        out = np.stack(preds, axis=1)
        return out[0] if squeeze else out


def main():
    cfg = Config.from_yaml(ROOT / "config" / "default.yaml")
    cfg.model.hidden = 32
    cfg.training.updates_per_phase = 80
    cfg.eval.audit_repeats_per_candidate = 1   # 开发规模：单次分支重放
    seed = 0

    # 训练（toy 开发流），主检查点 = k_main=1（B 已学）
    torch = __import__("torch")
    env_toy = RampMergeEnv(max_steps=cfg.env.max_episode_steps)
    rng = np.random.default_rng(seed)
    stream = [collect_phase(env_toy, r, 800, rng, cfg.env.max_episode_steps) for r in ("A", "B")]
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    torch.manual_seed(seed)
    pretrained = pretrain_m0(model, stream[0], cfg, seed)
    ckpts, _ = train_arm("sequential", model, stream, cfg, seed, pretrained=pretrained)
    model.load_state_dict(ckpts[1]); model.eval()   # k_main=1

    from src.env.sumo_scenario import SumoRampMerge, HAVE_SUMO
    if not HAVE_SUMO:
        print("SKIP: 未安装 SUMO/traci"); return
    env = SumoRampMerge.from_defaults("A")
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)

    dps = collect_decision_points(env, "A", cfg, seed, n_states=3, max_episodes=150)
    print(f"collected {len(dps)} SUMO decision points")

    records = []
    for k, dp in enumerate(dps):
        # 前缀重放一致性
        env.reset(dp.regime, dp.init)
        early = False
        for a in dp.prefix_actions:
            _, done, _ = env.step(a)
            if done:
                early = True; break
        replay_ok = (not early) and np.allclose(env.state, dp.obs, atol=1e-9)

        out = evaluate_candidates(model, planner, env, dp, cfg)
        perm = list(reversed(range(planner.n_profiles)))
        out_perm = evaluate_candidates(model, planner, env, dp, cfg, candidate_order=perm)
        perm_ok = bool(np.allclose(out["env_costs"], out_perm["env_costs"], equal_nan=True))

        # 模型干预（planner 是否用预测）
        h = model.encode_history(dp.obs_hist, dp.act_hist)
        idx0, c0 = planner.plan(model, dp.obs, h=h)
        idxb, cb = planner.plan(_BiasedModel(model, (+5.0, +5.0)), dp.obs, h=h)

        records.append({
            "dp": k, "regime": dp.regime,
            "prefix_len": len(dp.prefix_actions),
            "prefix_replay_reproduced": replay_ok,
            "permutation_invariant": perm_ok,
            "u_hat": out["u_hat"],
            "R": out["R"],
            "pred_costs": [round(float(c), 3) for c in out["pred_costs"]],
            "env_costs": [round(float(c), 3) if np.isfinite(c) else None for c in out["env_costs"]],
            "done_reasons": [r[0] if r else None for r in out["done_reasons"]],
            "intervention_bias": [5.0, 5.0],
            "intervention_candidate": [int(idx0), int(idxb)],
            "intervention_action_changed": bool(idx0 != idxb),
            "intervention_max_cost_delta": round(float(np.max(np.abs(c0 - cb))), 3),
        })
        print(f"  dp{k}: replay_ok={replay_ok} perm_ok={perm_ok} u_hat={out['u_hat']} "
              f"R={out['R']:.3f} intervention_changed={idx0 != idxb}")

    out = ROOT / "results" / "ranking_audit_dev.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved {out} ({len(records)} records)")


if __name__ == "__main__":
    main()
