"""固定规划器：公共候选轨迹评分器（§7.8）。

- 候选集、时域、代价、风险项、约束、回退逻辑全部相同。
- 只查询学习型模型 + 公开地图（对象状态），不偷调真实模拟器。
- 代价由预测状态计算，不另训 reward head。
- 模型改变 → 规划器选择可能改变，这正是要测量的效应（"固定规划器"≠动作序列不变）。
- 候选集覆盖"等待/缓行 → 并入"的分段剖面（piecewise profile）。

统一（修复）：
- :func:`plan` 接受真实历史编码 h，每个候选从同一 h 副本出发（批量 rollout 分支互不污染）。
- :func:`cost_from_gaps` 是**纯函数**，规划端（预测轨迹）与真实分支审计端（环境轨迹）调用
  同一个评分器，代价语义完全一致。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import PlannerConfig
from .world_model import WorldModel, I_XT, I_XL


def cost_from_gaps(gap_trail: Sequence[float], gap_lead: Sequence[float],
                   comfort: float, cfg: PlannerConfig, tailgate_m: float = 3.0) -> float:
    """公共候选代价纯函数：由纵向间隙轨迹 + 候选 comfort 计算标量代价。

    与部署规划器、真实分支审计共用同一语义：
    - safety = 全时域最大 tailgate 违反（间隙不足）+ 追尾（gap<=0）惩罚
    - goal   = 末端 gap 居中
    - comfort = 候选自身分段加速度代价
    """
    gap = np.asarray(gap_trail, dtype=np.float64)
    lead = np.asarray(gap_lead, dtype=np.float64)
    safety = float(np.max(np.maximum(0.0, tailgate_m - gap)))
    if gap.size and float(np.min(gap)) <= 0.0:
        safety += 5.0
    goal = float(abs((float(gap[-1]) - float(lead[-1])) / 2.0))
    return (cfg.cost_w_safety * safety
            + cfg.cost_w_comfort * comfort
            + cfg.cost_w_goal * goal)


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

    @property
    def n_profiles(self) -> int:
        return len(self._profiles)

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
        """每个候选 = 分段剖面：前 switch 步 a1，之后 a2（完整 H 步动作序列）。"""
        sw = self.switch
        seqs = []
        for a1, a2, _ in self._profiles:
            seq = np.empty((self.cfg.horizon, 1), dtype=np.float32)
            seq[:sw, 0] = a1
            seq[sw:, 0] = a2
            seqs.append(seq)
        return seqs

    def plan(self, model: WorldModel, obs: np.ndarray,
             h: Optional[torch.Tensor] = None) -> Tuple[int, np.ndarray]:
        """返回 (最佳候选索引, 各候选预测代价)。

        h: 真实历史编码（(1, hidden)）；None 表示零初始化（仅用于无历史的单点诊断）。
        批量 rollout 全部候选；每个候选是独立 batch 行，从同一 h 副本出发，互不污染。
        """
        acts = np.stack(self.candidate_action_seqs(), axis=0)          # (C, H, 1)
        obs_batch = np.tile(np.asarray(obs, dtype=np.float32)[None], (len(self._profiles), 1))
        preds = model.rollout(obs_batch, acts, h0=h)                    # (C, H+1, obs_dim)
        costs = np.array([cost_from_gaps(preds[i][:, I_XT], preds[i][:, I_XL],
                                         self._profiles[i][2], self.cfg, self.tailgate_m)
                          for i in range(len(self._profiles))])
        return int(np.argmin(costs)), costs

    def plan_from_history(self, model: WorldModel, obs_hist, act_hist
                          ) -> Tuple[int, np.ndarray]:
        """从真实历史编码 h 后规划（部署统一接口）。"""
        h = model.encode_history(obs_hist, act_hist)
        obs_now = np.asarray(obs_hist, dtype=np.float32)[-1]
        return self.plan(model, obs_now, h=h)
