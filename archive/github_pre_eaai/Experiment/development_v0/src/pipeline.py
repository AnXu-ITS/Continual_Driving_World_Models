"""实验编排：按 §11.3 执行顺序串联各步骤（toy env 可完整跑通，SUMO 需装 sumo/traci）。

步骤：1 最小验证 → 2 可辨识性 → 3 开发冻结 → 4 主比较 → 5 候选排序审计。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .env.toy_env import RampMergeEnv, InitCondition, OBS_DIM, ACT_DIM
from .model.world_model import WorldModel
from .model.planner import Planner
from .training.trainer import collect_phase, train_arm, ARMS
from .training.identifiability import run_identifiability
from .eval.audit_matrix import compute_audit, closed_loop_episode
from .eval.ranking_diagnostic import ranking_diagnostic
from .eval.stats import paired_mean_diff

REGIME_COL = {"A": 0, "B": 1}


def step1_min_validation(env: RampMergeEnv, cfg: Config) -> dict:
    """§11.3 步骤1：真实动作响应、模型可学、预测实际影响动作。"""
    # (a) 响应随自车行为变化（§7.3）
    resp_diff = RampMergeEnv.response_differs("A", InitCondition(), (0.0, 1.5))
    # (b) 模型可学：小规模拟合后 NLL 下降
    rng = np.random.default_rng(0)
    segs = collect_phase(env, "A", 800, rng)
    assert segs, "采集不到 segment，检查 seq_len 与数据量"
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden)
    from .model.world_model import nll_loss
    import torch
    from .model.buffer import to_batch
    obs, act = to_batch(segs[:8])
    loss0 = nll_loss(model, torch.as_tensor(obs, dtype=torch.float32),
                     torch.as_tensor(act, dtype=torch.float32)).item()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    for _ in range(50):
        idx = rng.integers(0, len(segs), size=16)
        obs, act = to_batch([segs[i] for i in idx])
        loss = nll_loss(model, torch.as_tensor(obs, dtype=torch.float32),
                        torch.as_tensor(act, dtype=torch.float32))
        opt.zero_grad(); loss.backward(); opt.step()
    obs, act = to_batch(segs[:8])
    loss1 = nll_loss(model, torch.as_tensor(obs, dtype=torch.float32),
                     torch.as_tensor(act, dtype=torch.float32)).item()
    # (c) 预测是否影响动作：打乱预测前后动作选择应不同（§7.8 开发检查）
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    obs0 = env.reset("A")
    idx1, _ = planner.plan(model, obs0)
    idx2, _ = planner.plan(model, obs0 * (np.random.default_rng(1).normal(1, 0.1, obs0.shape)))
    return {"response_differs": resp_diff, "nll_before": loss0, "nll_after": loss1,
            "learns": loss1 < loss0, "action_changes_with_pred": idx1 != idx2}


def main_comparison(env: RampMergeEnv, cfg: Config, seed: int) -> dict:
    """§8.2 主比较：旧情境上 Reservoir vs FIFO 的配对差（预测 NLL + 行为成功率）。"""
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    out = {}
    for order in cfg.eval.orders:
        rng = np.random.default_rng(seed)
        stream = [collect_phase(env, r, cfg.eval.steps_per_phase, rng) for r in order]
        audits = {}
        for arm in ARMS:
            model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden)
            checkpoints = train_arm(arm, model, stream, cfg, seed)
            audits[arm] = compute_audit(checkpoints, order, model, planner, env, cfg, seed)
        # 关键 checkpoint：第 1 阶段学完、返回旧情境重学之前
        old_regime = order[0]
        col = REGIME_COL[old_regime]
        k = 1 if len(order) >= 2 else 0
        res = {"order": order, "old_regime": old_regime, "checkpoint_phase": k}
        res["reservoir"] = {"E": audits["reservoir"].E[k, col], "S": audits["reservoir"].S[k, col]}
        res["fifo"] = {"E": audits["fifo"].E[k, col], "S": audits["fifo"].S[k, col]}
        res["frozen"] = {"E": audits["frozen"].E[k, col], "S": audits["frozen"].S[k, col]}
        res["sequential"] = {"E": audits["sequential"].E[k, col], "S": audits["sequential"].S[k, col]}
        out[order] = res
    return out


def run_pipeline(cfg: Config | None = None, seed: int = 0) -> dict:
    cfg = cfg or Config()
    env = RampMergeEnv(max_steps=cfg.env.max_episode_steps)
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)

    s1 = step1_min_validation(env, cfg)
    ident = run_identifiability(env, cfg, seed)
    # 开发冻结：把默认配置落盘（正式运行必须用该冻结版本，不再按测试结果改）
    exp_dir = Path(__file__).resolve().parents[1]
    cfg.freeze(exp_dir / "config" / "frozen.json")

    main_res = main_comparison(env, cfg, seed)

    # 候选排序诊断：对 Reservoir 在 B 学完 checkpoint 上、于旧 A 的留出决策状态求 R_k(h)
    rng = np.random.default_rng(seed)
    stream = [collect_phase(env, r, cfg.eval.steps_per_phase // 4, rng) for r in "ABA"]
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden)
    checkpoints = train_arm("reservoir", model, stream, cfg, seed)
    model.load_state_dict(checkpoints[1])
    model.eval()
    decision_states = []
    for _ in range(30):
        s = env.reset("A", InitCondition(initial_gap=float(rng.uniform(12, 22))))
        decision_states.append((s.copy(), "A"))
    rank = ranking_diagnostic(model, planner, env, decision_states, cfg)

    return {"step1": s1, "identifiability": ident, "main_comparison": main_res,
            "ranking_diagnostic": {"mean_R": rank["mean_R"], "pct_zero_R": rank["pct_zero_R"]}}
