"""版本 × 情境审计矩阵（§8.1–§8.2）。

E_{k,j} = E[l(M_k; D_j^test)]          预登记预测损失（多步 NLL）
S_{k,j} = Pr(规定时限内完成并线且无预定义违例 | M_k, P, E_j)

关键纪律：必须在返回 A 并重新训练之前测试 A——审计矩阵按"每个阶段末 checkpoint × 每个情境"展开，
phase 1（B 学完）的 checkpoint 在 phase 2（A 重学）之前即对 A 情境求值。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, InitCondition
from ..model.planner import Planner
from ..model.world_model import WorldModel, nll_loss
from ..training.trainer import collect_phase


@dataclass
class AuditResult:
    order: List[str]                 # 每阶段的 regime，如 ['A','B','A']
    E: np.ndarray                    # (n_checkpoints, 2)  预测 NLL，列 = [A, B]
    S: np.ndarray                    # (n_checkpoints, 2)  行为成功率
    S_violation: np.ndarray          # (n_checkpoints, 2)  违例率（碰撞/贴尾）
    S_timeout: np.ndarray            # (n_checkpoints, 2)  超时率
    n_episodes: int


def _nll_on_heldout(model: WorldModel, segs) -> float:
    if not segs:
        return float("nan")
    from ..model.buffer import to_batch
    obs, act = to_batch(segs)
    with torch.no_grad():
        return float(nll_loss(model, torch.as_tensor(obs, dtype=torch.float32),
                              torch.as_tensor(act, dtype=torch.float32)).item())


def closed_loop_episode(model: WorldModel, planner: Planner, env: RampMergeEnv,
                        regime: str, init: InitCondition) -> dict:
    """固定规划器闭环：每步用当前模型预测各候选、执行首个控制段、重规划。"""
    obs = env.reset(regime, init)
    for _ in range(env.max_steps):
        best_idx, _ = planner.plan(model, obs)
        obs, done, info = env.step(planner.candidates[best_idx])
        if done:
            break
    return info


def compute_audit(checkpoints: List[dict], order: List[str], model: WorldModel,
                  planner: Planner, env: RampMergeEnv, cfg: Config, seed: int) -> AuditResult:
    regimes = ["A", "B"]
    rng = np.random.default_rng(seed)

    # 固定留出预测测试集（对所有 checkpoint 相同，保证可比）
    heldout = {r: collect_phase(env, r, cfg.eval.steps_per_phase // 4, rng) for r in regimes}
    # 固定测试初始条件（§8.4 分层在真实实现中按层展开）
    test_inits = {
        r: [InitCondition(initial_gap=float(rng.uniform(12, 22)),
                          relative_speed=float(rng.uniform(-3, 0)),
                          main_speed=float(rng.uniform(12, 16)),
                          seed=int(rng.integers(0, 1_000_000)))
            for _ in range(cfg.eval.n_test_episodes_per_regime)]
        for r in regimes
    }

    K = len(checkpoints)
    E = np.full((K, 2), np.nan)
    S = np.zeros((K, 2))
    S_violation = np.zeros((K, 2))
    S_timeout = np.zeros((K, 2))

    for k, ckpt in enumerate(checkpoints):
        model.load_state_dict(ckpt)
        model.eval()
        for j, r in enumerate(regimes):
            E[k, j] = _nll_on_heldout(model, heldout[r])
            ok = viol = tout = 0
            for init in test_inits[r]:
                info = closed_loop_episode(model, planner, env, r, init)
                if info["merged"] and not (info["collision"] or info["tailgate"]):
                    ok += 1
                if info["collision"] or info["tailgate"]:
                    viol += 1
                if info["timeout"]:
                    tout += 1
            n = len(test_inits[r])
            S[k, j] = ok / n
            S_violation[k, j] = viol / n
            S_timeout[k, j] = tout / n

    return AuditResult(order, E, S, S_violation, S_timeout, cfg.eval.n_test_episodes_per_regime)


def forgetting_drop(E_or_S: np.ndarray, order: List[str]) -> np.ndarray:
    """历史下降 F = 当前值 − 首次学完时基线（§8.2）。返回同形状矩阵。"""
    baseline = E_or_S[0].copy()
    return E_or_S - baseline[np.newaxis, :]
