"""候选动作排序保持诊断（§8.3，修复版）。

R_k(h) = c_env(h, û_k) − min_u c_env(h, u)

修复要点（与部署规划完全对齐）：
- 相同真实历史：从决策点前的真实观测/动作历史编码 h。
- 相同完整候选：执行 planner.candidate_action_seqs() 的**完整 H 步动作序列**，不再只取首个加速度。
- 相同时域/代价：环境分支执行 H 步，规划端与真实分支调用同一个 :func:`planner.cost_from_gaps`。
- 相同起点：从初始条件重放原动作前缀到分叉点（不用 set_state/moveTo 近似摆位）。
- 相同检查点：由调用方加载主比较检查点（不再固定 checkpoints[-1]）。
- 所有分支 = 测试侧审计，不用于更新模型/回放采样/风险阈值/候选模板。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..env.toy_env import RampMergeEnv, InitCondition, I_XT, I_XL, I_INTENT, collection_policy
from ..model.planner import Planner, cost_from_gaps
from ..model.world_model import WorldModel


@dataclass
class DecisionPoint:
    regime: str
    init: InitCondition
    prefix_actions: List[float]   # 从 episode 起点到决策点的动作序列（可重放）
    obs: np.ndarray               # 决策点当前观测
    obs_hist: np.ndarray          # (H+1, dim) 决策点历史观测
    act_hist: np.ndarray          # (H, dim)   决策点历史动作


def _done_reason(info: dict) -> str:
    for k in ("collision", "tailgate", "abnormal_removal", "merged", "normal_arrival", "timeout"):
        if info.get(k):
            return k
    return "horizon"


def collect_decision_points(env: RampMergeEnv, regime: str, cfg: Config, seed: int,
                            n_states: int = 20, max_episodes: int = 400) -> List[DecisionPoint]:
    """用固定采集策略逼近前车使 intent 触发，捕获决策点（含可重放前缀 + 历史）。"""
    rng = np.random.default_rng(seed + 999)
    H = int(cfg.env.history_steps)
    points: List[DecisionPoint] = []
    for _ in range(max_episodes):
        if len(points) >= n_states:
            break
        init = InitCondition(initial_gap=float(rng.uniform(12, 22)),
                             relative_speed=float(rng.uniform(-3, 0)),
                             main_speed=float(rng.uniform(12, 16)),
                             seed=int(rng.integers(0, 1_000_000)))
        obs = env.reset(regime, init)
        obs_hist = deque(maxlen=H + 1)
        act_hist = deque(maxlen=H)
        obs_hist.append(obs)
        prefix: List[float] = []
        for _ in range(env.max_steps):
            if obs[I_INTENT] > 0.5:
                oh = np.array(list(obs_hist), dtype=np.float32)
                ah = np.array(list(act_hist), dtype=np.float32).reshape(-1, 1)
                points.append(DecisionPoint(regime, init, list(prefix), obs.copy(), oh, ah))
                break
            a = collection_policy(obs, rng)
            obs, done, _ = env.step(a)
            prefix.append(a)
            act_hist.append(a)
            obs_hist.append(obs)
            if done:
                break
    return points[:n_states]


def branch_cost(env: RampMergeEnv, dp: DecisionPoint, action_seq: np.ndarray,
                comfort: float, cfg: Config) -> Tuple[float, List[str]]:
    """从初始条件重放原动作前缀，再执行完整候选序列，用同一代价函数计算真实代价。"""
    tailgate_m = env.tailgate_m
    costs: List[float] = []
    reasons: List[str] = []
    for _ in range(cfg.eval.audit_repeats_per_candidate):
        env.reset(dp.regime, dp.init)
        early = False
        for a in dp.prefix_actions:
            _, done, _ = env.step(a)
            if done:
                early = True
                break
        if early:
            costs.append(float("inf"))
            reasons.append("prefix_terminated")
            continue
        gap_traj = [float(env.state[I_XT])]
        lead_traj = [float(env.state[I_XL])]
        reason = "horizon"
        for a in action_seq[:, 0]:
            _, done, info = env.step(float(a))
            gap_traj.append(float(env.state[I_XT]))
            lead_traj.append(float(env.state[I_XL]))
            if done:
                reason = _done_reason(info)
                break
        # Fixed-horizon proxy audit: terminal observations become absorbing states.
        # This remains a gap-proxy regret, not full task-success regret.
        while len(gap_traj) < len(action_seq) + 1:
            gap_traj.append(gap_traj[-1])
            lead_traj.append(lead_traj[-1])
        costs.append(cost_from_gaps(gap_traj, lead_traj, comfort, cfg.planner, tailgate_m))
        reasons.append(reason)
    return float(np.mean(costs)), reasons


def evaluate_candidates(model: WorldModel, planner: Planner, env: RampMergeEnv,
                        dp: DecisionPoint, cfg: Config,
                        candidate_order: Optional[Sequence[int]] = None, reference=None) -> dict:
    """在单个决策点上：规划选优 + 对每个完整候选做真实分支审计。返回 R 与两套代价。"""
    import time
    start=time.perf_counter()
    h = model.encode_history(dp.obs_hist, dp.act_hist)
    u_hat, pred_costs = planner.plan(model, dp.obs, h=h)
    prediction_seconds=time.perf_counter()-start
    start=time.perf_counter()
    cand_seqs = planner.candidate_action_seqs()
    comforts = [p[2] for p in planner._profiles]
    order = list(candidate_order) if candidate_order is not None else list(range(len(cand_seqs)))
    env_costs = np.full(len(cand_seqs), np.nan)
    done_reasons: List[List[str]] = [[] for _ in cand_seqs]
    if reference is None:
        for i in order:
            env_costs[i], done_reasons[i] = branch_cost(env, dp, cand_seqs[i], comforts[i], cfg)
    else:
        env_costs = np.array(reference["env_costs"], copy=True)
        done_reasons = reference["done_reasons"]
        if reference["key"] != reference_key(dp, planner, cfg):
            raise ValueError("Candidate consequence cache does not match prefix/candidates/protocol")
    R = float(env_costs[u_hat] - np.nanmin(env_costs))
    return {"R": R, "u_hat": int(u_hat), "pred_costs": np.asarray(pred_costs),
            "env_costs": env_costs, "done_reasons": done_reasons,
            'prediction_planning_seconds':prediction_seconds,'branch_seconds':time.perf_counter()-start,
            'branch_reused':reference is not None}


def ranking_diagnostic(model: WorldModel, planner: Planner, env: RampMergeEnv,
                       decision_points: List[DecisionPoint], cfg: Config, references=None) -> dict:
    """返回每个决策点的 R_k(h) 以及预测/真实候选代价。"""
    Rs: List[float] = []
    pred_costs: List[np.ndarray] = []
    env_costs: List[np.ndarray] = []
    done_reasons: List[List[List[str]]] = []
    u_hats: List[int] = []
    timings=[]
    for index, dp in enumerate(decision_points):
        out = evaluate_candidates(model, planner, env, dp, cfg,
                                 reference=references[index] if references is not None else None)
        Rs.append(out["R"])
        pred_costs.append(out["pred_costs"])
        env_costs.append(out["env_costs"])
        done_reasons.append(out["done_reasons"])
        u_hats.append(out["u_hat"])
        timings.append({k:out[k] for k in ('prediction_planning_seconds','branch_seconds','branch_reused')})
    R = np.array(Rs)
    return {"R": R, "pred_costs": pred_costs, "env_costs": env_costs,
            "done_reasons": done_reasons, "u_hat": u_hats,'timings':timings,
            "mean_R": float(np.nanmean(R)), "pct_zero_R": float(np.mean(R <= 1e-6))}


def reference_key(dp, planner, cfg):
    from dataclasses import asdict
    from ..run_io import digest
    return digest({"init": asdict(dp.init), "regime": dp.regime,
                   "prefix": dp.prefix_actions, "obs": dp.obs,
                   "candidates": planner.candidate_action_seqs(), "config": asdict(cfg)})
