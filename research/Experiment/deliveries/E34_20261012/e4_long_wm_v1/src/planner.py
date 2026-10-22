"""E4 固定候选规划器（协议 §5.3、§5.5；交接 §6.1）。

候选数目的**真实来源**
----------------------
交接 §6.1 写"7 恒加速度 + 9 等待后加速 + 4 加速后巡航 = 20"。
本模块不照抄这句话，而是逐行核对 `reference/charter_v1/src/model/planner.py`：

    accel_set = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]        → 7 个恒定加速度剖面
    for a1 in (-0.8, -0.4, 0.0): for a2 in (1.0, 1.5, 2.0)     → 3 × 3 = 9
    for a1 in (1.5, 2.0):        for a2 in (0.0, 0.5)          → 2 × 2 = 4
    ------------------------------------------------------------------
    合计 7 + 9 + 4 = 20 个 (a1, a2, comfort) 两段式剖面

结论：**参考源码本身就是 20 个候选**，与交接文字一致。旧配置里的 `n_candidates=7`
只是"基础恒定加速度"那一组的数量（`PlannerConfig.n_candidates`），不能误裁成 7。
`switch = max(1, int(horizon * 0.4)) = 6`（H=15）：前 6 步用 a1，之后用 a2。

评分（纯函数，与真实分支审计共用同一语义）
------------------------------------------
    safety = max_t max(0, tailgate_m - gap_trail_t)   （若 min_t gap_trail_t <= 0 再 +5）
    goal   = |(gap_trail[-1] - gap_lead[-1]) / 2|
    cost   = 1.0*safety + 0.1*comfort + 0.5*goal

**是否含起点**：参考实现的 `preds` 形状是 `(H+1, obs_dim)`，第 0 行就是当前观测，
而 `cost_from_gaps` 接收整段 `preds[:, I_XT]`。因此 safety 的最大值**包含起点**（当前间隙），
goal 只用最后一步。E4 保持同一语义（本模块的 `include_start_point=True` 常量显式记录该事实）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .replay import OBS_DIM
from .sumo_env import I_XL, I_XT

# 参考基线候选集定义（逐字复制）
DEFAULT_ACCEL_SET: Tuple[float, ...] = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
WAIT_A1: Tuple[float, ...] = (-0.8, -0.4, 0.0)
WAIT_A2: Tuple[float, ...] = (1.0, 1.5, 2.0)
CRUISE_A1: Tuple[float, ...] = (1.5, 2.0)
CRUISE_A2: Tuple[float, ...] = (0.0, 0.5)

GROUP_CONSTANT = "constant_accel"
GROUP_WAIT_THEN_ACCEL = "wait_then_accel"
GROUP_ACCEL_THEN_CRUISE = "accel_then_cruise"

PROFILE_GROUP_COUNTS: Dict[str, int] = {
    GROUP_CONSTANT: len(DEFAULT_ACCEL_SET),                # 7
    GROUP_WAIT_THEN_ACCEL: len(WAIT_A1) * len(WAIT_A2),    # 9
    GROUP_ACCEL_THEN_CRUISE: len(CRUISE_A1) * len(CRUISE_A2),  # 4
}
EXPECTED_N_PROFILES: int = sum(PROFILE_GROUP_COUNTS.values())   # 20

# 评分函数是否包含轨迹起点（参考实现事实，见模块 docstring）
INCLUDE_START_POINT: bool = True


@dataclass
class PlannerConfig:
    horizon: int = 15
    # 旧字段语义保留：基础恒定加速度组的数量（不是总候选数）
    n_candidates: int = len(DEFAULT_ACCEL_SET)
    accel_set: Sequence[float] = field(default_factory=lambda: list(DEFAULT_ACCEL_SET))
    cost_w_safety: float = 1.0
    cost_w_comfort: float = 0.1
    cost_w_goal: float = 0.5
    tailgate_m: float = 3.0
    n_particles: int = 8

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["accel_set"] = list(self.accel_set)
        d["n_profiles"] = EXPECTED_N_PROFILES
        return d


@dataclass(frozen=True)
class Profile:
    index: int
    a1: float
    a2: float
    comfort: float
    group: str

    def to_dict(self) -> dict:
        return {"index": self.index, "a1": self.a1, "a2": self.a2,
                "comfort": self.comfort, "group": self.group}


def cost_from_gaps(gap_trail: Sequence[float], gap_lead: Sequence[float], comfort: float,
                   cfg: PlannerConfig, tailgate_m: Optional[float] = None) -> float:
    """公共候选代价**纯函数**（部署规划与真实分支审计共用同一语义）。"""
    tg = float(cfg.tailgate_m if tailgate_m is None else tailgate_m)
    gap = np.asarray(gap_trail, dtype=np.float64)
    lead = np.asarray(gap_lead, dtype=np.float64)
    safety = float(np.max(np.maximum(0.0, tg - gap))) if gap.size else 0.0
    if gap.size and float(np.min(gap)) <= 0.0:
        safety += 5.0
    goal = float(abs((float(gap[-1]) - float(lead[-1])) / 2.0)) if gap.size else 0.0
    return float(cfg.cost_w_safety * safety + cfg.cost_w_comfort * float(comfort)
                 + cfg.cost_w_goal * goal)


class Planner:
    """固定候选集规划器：候选、时域、代价与参考实现一致。"""

    def __init__(self, cfg: Optional[PlannerConfig] = None):
        self.cfg = cfg or PlannerConfig()
        self.profiles: List[Profile] = self._build_profiles()
        if len(self.profiles) != EXPECTED_N_PROFILES:
            raise AssertionError(f"候选剖面数应为 {EXPECTED_N_PROFILES}，实际 {len(self.profiles)}")

    # ---- 结构 ----
    def _build_profiles(self) -> List[Profile]:
        h = int(self.cfg.horizon)
        sw = self.switch
        out: List[Profile] = []
        for a in self.cfg.accel_set:
            out.append(Profile(len(out), float(a), float(a), abs(float(a)), GROUP_CONSTANT))
        for a1 in WAIT_A1:
            for a2 in WAIT_A2:
                comfort = (abs(a1) * sw + abs(a2) * (h - sw)) / h
                out.append(Profile(len(out), float(a1), float(a2), float(comfort),
                                   GROUP_WAIT_THEN_ACCEL))
        for a1 in CRUISE_A1:
            for a2 in CRUISE_A2:
                comfort = (abs(a1) * sw + abs(a2) * (h - sw)) / h
                out.append(Profile(len(out), float(a1), float(a2), float(comfort),
                                   GROUP_ACCEL_THEN_CRUISE))
        return out

    @property
    def switch(self) -> int:
        return max(1, int(self.cfg.horizon * 0.4))

    @property
    def n_profiles(self) -> int:
        return len(self.profiles)

    def candidate_action_seqs(self) -> np.ndarray:
        """(C, H, 1)：前 switch 步 a1，之后 a2。"""
        sw = self.switch
        H = int(self.cfg.horizon)
        seqs = np.empty((len(self.profiles), H, 1), dtype=np.float32)
        for i, p in enumerate(self.profiles):
            seqs[i, :sw, 0] = p.a1
            seqs[i, sw:, 0] = p.a2
        return seqs

    def first_actions(self) -> np.ndarray:
        """每个候选在本步实际施加的动作（= a1），与参考 `Planner.candidates` 一致。"""
        return np.array([p.a1 for p in self.profiles], dtype=np.float32)

    def profile_table(self) -> List[dict]:
        return [p.to_dict() for p in self.profiles]

    def group_counts(self) -> Dict[str, int]:
        out = {k: 0 for k in PROFILE_GROUP_COUNTS}
        for p in self.profiles:
            out[p.group] = out.get(p.group, 0) + 1
        return out

    # ---- 评分 ----
    def costs_from_prediction(self, mean_traj: np.ndarray) -> np.ndarray:
        """对每个候选的（粒子平均）预测轨迹计算代价。mean_traj: (C, H+1, obs_dim)。"""
        traj = np.asarray(mean_traj, dtype=np.float64)
        return np.array([
            cost_from_gaps(traj[i, :, I_XT], traj[i, :, I_XL], self.profiles[i].comfort, self.cfg)
            for i in range(len(self.profiles))
        ], dtype=np.float64)

    def plan_from_prediction(self, mean_traj: np.ndarray) -> Tuple[int, np.ndarray]:
        costs = self.costs_from_prediction(mean_traj)
        return int(np.argmin(costs)), costs

    def plan(self, model, obs_hist: np.ndarray, act_hist: np.ndarray, eval_id: int,
             n_particles: Optional[int] = None) -> dict:
        """从真实历史编码 → 20 候选 × K 粒子 prior 展开 → 用粒子平均轨迹评分。

        返回 dict：best_index、costs、first_action_*、mean_traj、粒子轨迹（用于审计）。
        """
        K = int(self.cfg.n_particles if n_particles is None else n_particles)
        cand = self.candidate_action_seqs()
        out = model.predict_candidates(np.asarray(obs_hist, dtype=np.float32),
                                       np.asarray(act_hist, dtype=np.float32),
                                       cand, K, int(eval_id))
        mean_traj = out["mean_traj"]
        best, costs = self.plan_from_prediction(mean_traj)
        first = self.first_actions()
        order = np.argsort(costs)
        return {
            "best_index": best,
            "costs": costs,
            "best_cost": float(costs[best]),
            "best_first_action": float(first[best]),
            "runner_up_index": int(order[1]) if len(order) > 1 else -1,
            "first_actions": first,
            "mean_traj": mean_traj,
            "particle_traj": out["particle_traj"],
            "n_particles": K,
            "eval_id": int(eval_id),
            "cost_includes_start_point": INCLUDE_START_POINT,
        }

    def plan_many(self, model, histories: Sequence[Tuple[np.ndarray, np.ndarray]],
                  eval_ids: Sequence[int], n_particles: Optional[int] = None) -> List[dict]:
        """对多个决策初态规划（每个初态独立 eval_id，保证粒子随机流可匹配）。"""
        return [self.plan(model, h, a, e, n_particles)
                for (h, a), e in zip(histories, eval_ids)]


def planner_registry() -> dict:
    """规划器结构登记（写入 protocol 文档/manifest，说明真实候选数来源）。"""
    p = Planner()
    return {
        "horizon": p.cfg.horizon,
        "switch": p.switch,
        "switch_rule": "max(1, int(horizon * 0.4))",
        "n_profiles_resolved_from_source": p.n_profiles,
        "profile_group_counts": p.group_counts(),
        "handoff_text_claim": {"constant_accel": 7, "wait_then_accel": 9,
                               "accel_then_cruise": 4, "total": 20},
        "handoff_claim_matches_source": bool(
            p.group_counts() == PROFILE_GROUP_COUNTS and p.n_profiles == EXPECTED_N_PROFILES),
        "old_config_n_candidates_meaning": "基础恒定加速度组数量，不是总候选数",
        "accel_set": list(p.cfg.accel_set),
        "cost_weights": {"safety": p.cfg.cost_w_safety, "comfort": p.cfg.cost_w_comfort,
                         "goal": p.cfg.cost_w_goal},
        "cost_formula": ("safety*1.0 + comfort*0.1 + |(gap_trail[-1]-gap_lead[-1])/2|*0.5, "
                         "safety = max_t max(0, 3.0 - gap_trail_t) + (5.0 if min_t gap_trail_t <= 0)"),
        "cost_includes_start_point": INCLUDE_START_POINT,
        "n_particles": p.cfg.n_particles,
        "particle_rng_key": "(eval_id, candidate_id, particle_id)",
        "profiles": p.profile_table(),
    }


if __name__ == "__main__":  # pragma: no cover
    import json
    print(json.dumps(planner_registry(), ensure_ascii=False, indent=2))
