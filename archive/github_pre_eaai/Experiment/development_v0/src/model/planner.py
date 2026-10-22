"""固定规划器：公共候选轨迹评分器（§7.8）。

- 候选集、时域、代价、风险项、约束、回退逻辑全部相同。
- 只查询学习型模型 + 公开地图（对象状态），不偷调真实模拟器。
- 代价由预测状态计算，尽量不另训 reward head。
- 模型改变 → 规划器选择可能改变，这正是要测量的效应（"固定规划器"≠动作序列不变）。
- 候选集覆盖"等待/缓行 → 并入"的分段剖面（piecewise profile），否则恒定加速度无法表达
  先减速让出间隙再加速并线这一基本并道机动。
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import PlannerConfig
from ..env.toy_env import I_XT, I_XL
from .world_model import WorldModel


class Planner:
    def __init__(self, cfg: PlannerConfig, tailgate_m: float = 3.0):
        self.cfg = cfg
        self.tailgate_m = tailgate_m
        # 每个 profile = (a1, a2, comfort)：前 switch 步用 a1，之后用 a2。
        self._profiles: List[Tuple[float, float, float]] = self._build_profiles()
        # 兼容接口：plan 返回的索引映射到"本步实际施加的动作"= profile 首步加速度 a1。
        self.candidates: List[float] = [p[0] for p in self._profiles]

    @property
    def switch(self) -> int:
        return max(1, int(self.cfg.horizon * 0.4))

    def _build_profiles(self) -> List[Tuple[float, float, float]]:
        h = self.cfg.horizon
        sw = self.switch
        profs: List[Tuple[float, float, float]] = []
        # (1) 恒定加速度（沿用时域整段）
        for a in self.cfg.accel_set:
            profs.append((a, a, abs(a)))
        # (2) 等待/缓行 → 并入（先低速稳住，再加速切入 gap）
        for a1 in (-0.8, -0.4, 0.0):
            for a2 in (1.0, 1.5, 2.0):
                comfort = (abs(a1) * sw + abs(a2) * (h - sw)) / h
                profs.append((a1, a2, comfort))
        # (3) 并入 → 巡航（先加速切入，再收油稳定）
        for a1 in (1.5, 2.0):
            for a2 in (0.0, 0.5):
                comfort = (abs(a1) * sw + abs(a2) * (h - sw)) / h
                profs.append((a1, a2, comfort))
        return profs

    def candidate_action_seqs(self) -> List[np.ndarray]:
        """每个候选 = 分段剖面：前 switch 步 a1，之后 a2。"""
        sw = self.switch
        seqs = []
        for a1, a2, _ in self._profiles:
            seq = np.empty((self.cfg.horizon, 1), dtype=np.float32)
            seq[:sw, 0] = a1
            seq[sw:, 0] = a2
            seqs.append(seq)
        return seqs

    def plan(self, model: WorldModel, obs: np.ndarray) -> tuple[int, np.ndarray]:
        """返回 (最佳候选索引, 各候选预测代价)。批量 rollout 全部候选，只依赖 model.rollout 的预测状态。"""
        acts = np.stack(self.candidate_action_seqs(), axis=0)          # (C, H, 1)
        obs_batch = np.tile(np.asarray(obs, dtype=np.float32)[None], (len(self._profiles), 1))
        preds = model.rollout(obs_batch, acts)                          # (C, H+1, obs_dim)
        costs = np.array([self._cost_from_pred(preds[i], self._profiles[i][2])
                          for i in range(len(self._profiles))])
        return int(np.argmin(costs)), costs

    def _cost_from_pred(self, pred: np.ndarray, comfort: float) -> float:
        # 观测为 ego 相对坐标：I_XT=gap_trail(x_e−x_trail)，I_XL=gap_lead(x_lead−x_e)
        gap = pred[:, I_XT]
        # 安全：间隙不足 + 追尾（gap<=0 表示自车落在 trailing 之后/贴尾）
        safety = float(np.max(np.maximum(0.0, self.tailgate_m - gap)))
        if np.min(gap) <= 0.0:
            safety += 5.0
        # 目标：向 gap 中心前进（gap_trail ≈ gap_lead 时居中）
        goal = float(abs((pred[-1, I_XT] - pred[-1, I_XL]) / 2.0))
        return (self.cfg.cost_w_safety * safety
                + self.cfg.cost_w_comfort * comfort
                + self.cfg.cost_w_goal * goal)
