"""候选动作排序保持诊断（§8.3）。

R_k(h) = c_env(h, û_k) − min_u c_env(h, u)

- 只在留出决策状态上做少量独立分支审计。
- 评估器从同一真实历史/状态出发，对每个候选执行相同控制语义，估计真实候选代价。
- 候选优选与代价计分分到独立重复批次（最小选择偏差），或只报告经验候选损失。
- 所有分支 = 测试侧审计，不用于更新模型/回放采样/风险阈值/候选模板。
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import Config
from ..env.toy_env import RampMergeEnv, I_XT, I_XL
from ..model.planner import Planner
from ..model.world_model import WorldModel


def env_cost(env: RampMergeEnv, tailgate_m: float, cfg: Config) -> float:
    """从当前真实环境状态计算候选代价（与 planner 的预测代价语义一致，但用真实状态）。

    观测为 ego 相对坐标：I_XT=gap_trail，I_XL=gap_lead。
    """
    s = env.state
    gap = s[I_XT]
    safety = max(0.0, tailgate_m - gap)
    if gap <= 0.0:
        safety += 5.0
    goal = abs((s[I_XT] - s[I_XL]) / 2.0)
    return (cfg.planner.cost_w_safety * safety
            + cfg.planner.cost_w_goal * goal)


def branch_cost(env: RampMergeEnv, state: np.ndarray, regime: str, a: float,
                cfg: Config, segment_steps: int = 5) -> float:
    """从同一状态出发，执行候选控制段（固定步数，不重规划），返回真实代价。

    使用统一跟踪器（env.step）；重复次数见 cfg.eval.audit_repeats_per_candidate（随机环境平均）。
    """
    tailgate_m = env.tailgate_m
    costs = []
    for _ in range(cfg.eval.audit_repeats_per_candidate):
        env.set_state(state, regime)
        for _ in range(segment_steps):
            _, done, _ = env.step(a)
            if done:
                break
        costs.append(env_cost(env, tailgate_m, cfg))
    return float(np.mean(costs))


def ranking_diagnostic(model: WorldModel, planner: Planner, env: RampMergeEnv,
                       decision_states: List[Tuple[np.ndarray, str]],
                       cfg: Config) -> dict:
    """返回每个决策状态的 R_k(h) 以及预测/真实候选代价。"""
    Rs: List[float] = []
    pred_costs: List[np.ndarray] = []
    env_costs: List[np.ndarray] = []
    for state, regime in decision_states:
        u_hat, pc = planner.plan(model, state)
        # 每个决策状态从干净进程出发（SUMO 反事实摆位需一致背景车，避免脏进程碰撞残留）
        env.reset(regime)
        ec = np.array([branch_cost(env, state, regime, a, cfg)
                       for a in planner.candidates])
        Rs.append(float(ec[u_hat] - ec.min()))
        pred_costs.append(pc)
        env_costs.append(ec)
    return {"R": np.array(Rs), "pred_costs": pred_costs, "env_costs": env_costs,
            "mean_R": float(np.mean(Rs)), "pct_zero_R": float(np.mean(np.array(Rs) <= 1e-6))}
