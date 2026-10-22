"""版本 × 情境审计矩阵（§8.1–§8.2）。

E_{k,j} = 条件 NLL（真正学习的随机交互变量，正确缩放，teacher-forced）
S_{k,j} = Pr(规定时限内完成并线且无预定义违例 | M_k, P, E_j)
另报 E_free = 同一真实历史出发的 H 步自由滚动误差（部署接口一致）。

关键纪律：必须在返回 A 并重新训练之前测试 A——审计矩阵按"每个阶段末 checkpoint × 每个情境"展开，
phase 1（B 学完）的 checkpoint 在 phase 2（A 重学）之前即对 A 情境求值。

修复：
- 闭环使用真实观测历史编码 h（与训练 burn-in 同一规则），规划不再每次清空历史。
- heldout 预测集 / 测试初始条件使用与训练流不同的种子（episode 级隔离）。
- forgetting 下降量按 E（越大越差）与 S（越大越好）分开定义。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, InitCondition
from ..model.planner import Planner
from ..model.world_model import WorldModel, conditional_nll, free_roll_error
from ..training.trainer import collect_phase


@dataclass
class AuditResult:
    order: List[str]                 # 每阶段的 regime，如 ['A','B','A']
    E: np.ndarray                    # (n_checkpoints, 2)  条件 NLL（学习维）
    E_free: np.ndarray               # (n_checkpoints, 2)  自由滚动平均 RMSE
    S: np.ndarray                    # (n_checkpoints, 2)  行为成功率
    S_violation: np.ndarray          # (n_checkpoints, 2)  违例率（碰撞/贴尾）
    S_timeout: np.ndarray            # (n_checkpoints, 2)  超时率
    n_episodes: int


def _nll_on_heldout(model: WorldModel, segs, history_steps: int) -> float:
    if not segs:
        return float("nan")
    from ..model.buffer import to_batch
    obs, act = to_batch(segs)
    burn_in = min(history_steps, act.shape[1] - 1)
    with torch.no_grad():
        return float(conditional_nll(model, torch.as_tensor(obs, dtype=torch.float32),
                                     torch.as_tensor(act, dtype=torch.float32),
                                     burn_in=burn_in).item())


def _free_roll_on_heldout(model: WorldModel, segs, history_steps: int) -> float:
    if not segs:
        return float("nan")
    errs = []
    for s in segs:
        H = min(history_steps, s.act.shape[0] - 1)
        if H <= 0 or s.act.shape[0] <= H:
            continue
        ref = s.obs[H:]                       # (T-H+1, dim)
        r = free_roll_error(model, s.obs[:H + 1], s.act[:H], s.act[H:], ref)
        if r["H"] > 0:
            errs.append(r["rmse"])
    if not errs:
        return float("nan")
    return float(np.mean(np.stack(errs)))


def closed_loop_episode(model: WorldModel, planner: Planner, env: RampMergeEnv,
                        regime: str, init: InitCondition, history_steps: int) -> dict:
    """固定规划器闭环：每步用真实观测历史编码 h 预测各候选、执行首个控制段、重规划。"""
    H = int(history_steps)
    obs_hist = deque(maxlen=H + 1)
    act_hist = deque(maxlen=H)
    obs = env.reset(regime, init)
    obs_hist.append(obs)
    for _ in range(env.max_steps):
        if len(act_hist) == H:
            h = model.encode_history(np.array(obs_hist, dtype=np.float32),
                                     np.array(act_hist, dtype=np.float32))
            best_idx, _ = planner.plan(model, obs, h=h)
        else:
            best_idx, _ = planner.plan(model, obs)   # 历史不足：与训练 burn-in 相同，零初始化
        obs, done, info = env.step(planner.candidates[best_idx])
        act_hist.append(planner.candidates[best_idx])
        obs_hist.append(obs)
        if done:
            break
    return info


def compute_audit(checkpoints: List[dict], order: List[str], model: WorldModel,
                  planner: Planner, env: RampMergeEnv, cfg: Config, seed: int) -> AuditResult:
    regimes = ["A", "B"]
    # 测试侧数据用与训练流不同的种子（episode 级隔离，避免 train/test 重叠）
    heldout_rng = np.random.default_rng(seed + 1_000_000)
    test_rng = np.random.default_rng(seed + 2_000_000)

    heldout = {r: collect_phase(env, r, cfg.eval.steps_per_phase // 4, heldout_rng) for r in regimes}
    test_inits = {
        r: [InitCondition(initial_gap=float(test_rng.uniform(12, 22)),
                          relative_speed=float(test_rng.uniform(-3, 0)),
                          main_speed=float(test_rng.uniform(12, 16)),
                          seed=int(test_rng.integers(0, 1_000_000)))
            for _ in range(cfg.eval.n_test_episodes_per_regime)]
        for r in regimes
    }

    H = int(cfg.env.history_steps)
    K = len(checkpoints)
    E = np.full((K, 2), np.nan)
    E_free = np.full((K, 2), np.nan)
    S = np.zeros((K, 2))
    S_violation = np.zeros((K, 2))
    S_timeout = np.zeros((K, 2))

    for k, ckpt in enumerate(checkpoints):
        model.load_state_dict(ckpt)
        model.eval()
        for j, r in enumerate(regimes):
            E[k, j] = _nll_on_heldout(model, heldout[r], H)
            E_free[k, j] = _free_roll_on_heldout(model, heldout[r], H)
            ok = viol = tout = 0
            for init in test_inits[r]:
                info = closed_loop_episode(model, planner, env, r, init, H)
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

    return AuditResult(order, E, E_free, S, S_violation, S_timeout,
                       cfg.eval.n_test_episodes_per_regime)


def forgetting_drop_E(E: np.ndarray) -> np.ndarray:
    """预测历史下降（E 越大越差）：F^E = E_k − E_0。"""
    return E - E[0][np.newaxis, :]


def forgetting_drop_S(S: np.ndarray) -> np.ndarray:
    """行为历史下降（S 越大越好）：F^S = S_0 − S_k。"""
    return S[0][np.newaxis, :] - S
