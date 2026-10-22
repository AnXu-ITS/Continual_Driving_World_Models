"""E4 混合转移：共享确定性运动学 + 少量学习变量。

协议 §5.2（E4-LONG-WM-DESIGN-v1.0）
----------------------------------
- **学习变量只有下一时刻的前/后车速度** `(v_trail, v_lead)`：速度预测器输出两维均值/尺度。
- 自车运动、位置以及两个 gap 由**共享运动学** + 所预测速度推进：

      v_e'      = clip(v_e + a * dt, 0, VMAX)
      x_e'      = x_e + v_e' * dt
      gap_trail'= gap_trail + (v_e' - v_trail') * dt
      gap_lead' = gap_lead  + (v_lead' - v_e') * dt

  其中 `gap_trail = x_ego - x_trail`、`gap_lead = x_lead - x_ego`，沿用参考点距离约定。
- `lane` 与 `intent` 由**冻结的确定性规则**产生，绝不进入潜在状态的反馈回路：
  - `lane' = lane`（纵向动作空间在 H 步内无法完成换道；与参考 `_apply_flags` 一致）
  - `intent' = 1.0 if (lane' < 1.0 and -gap_trail' < APPROACH_M) else 0.0`

  这是本项目场景的已知控制条件（与 toy/SUMO 的 `_update_intent` / `_merge_intent` 语义一致），
  不是网络的无监督输出，因此该规则不参与梯度、不接收任何隐向量。
- 请求动作是**请求命令**，不是预知的实际执行量；执行偏差在审计中单独记录。
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from .sumo_env import (APPROACH_M, DT, I_INTENT, I_LE, I_VE, I_XE, I_XL, I_XT, OBS_DIM, VMAX)

LEARNED_DIMS: Tuple[int, int] = (4, 6)   # v_trail, v_lead（观测索引）
LEARNED_NAMES: Tuple[str, str] = ("v_trail", "v_lead")

# 速度预测器的尺度上下界（对数尺度裁剪；开发期已写清，见 method_diff.md）
MIN_SCALE: float = 0.05
MAX_SCALE: float = 25.0


def frozen_intent(lane: torch.Tensor, gap_trail: torch.Tensor) -> torch.Tensor:
    """冻结的 intent 规则（不可微、不接收隐向量）。"""
    return ((lane < 1.0) & ((-gap_trail) < APPROACH_M)).to(torch.float32)


def kinematics_step_torch(obs_prev: torch.Tensor, v_trail_next: torch.Tensor,
                          v_lead_next: torch.Tensor, action: torch.Tensor,
                          dt: float = DT, vmax: float = VMAX) -> torch.Tensor:
    """由共享运动学 + 学习到的他车速度推出下一步**完整状态**（B, 8）。

    `obs_prev` (B, 8)；`action` (B, 1) 或 (B,)。
    """
    if action.dim() == 1:
        action = action[:, None]
    v_e = torch.clamp(obs_prev[:, I_VE] + action[:, 0] * dt, 0.0, vmax)
    x_e = obs_prev[:, I_XE] + v_e * dt
    gap_trail = obs_prev[:, I_XT] + (v_e - v_trail_next) * dt
    gap_lead = obs_prev[:, I_XL] + (v_lead_next - v_e) * dt
    lane = obs_prev[:, I_LE]
    out = torch.empty_like(obs_prev)
    out[:, I_XE] = x_e
    out[:, I_VE] = v_e
    out[:, I_LE] = lane
    out[:, I_XT] = gap_trail
    out[:, 4] = v_trail_next
    out[:, I_XL] = gap_lead
    out[:, 6] = v_lead_next
    out[:, I_INTENT] = frozen_intent(lane, gap_trail)
    return out


def kinematics_step_np(obs_prev: np.ndarray, v_trail_next: float, v_lead_next: float,
                       action: float, dt: float = DT, vmax: float = VMAX) -> np.ndarray:
    """numpy 版（评测 / 规划 / 手算测试；与 torch 版逐位一致）。"""
    o = np.asarray(obs_prev, dtype=np.float64)
    v_e = float(np.clip(o[I_VE] + float(action) * dt, 0.0, vmax))
    x_e = float(o[I_XE] + v_e * dt)
    gap_trail = float(o[I_XT] + (v_e - float(v_trail_next)) * dt)
    gap_lead = float(o[I_XL] + (float(v_lead_next) - v_e) * dt)
    lane = float(o[I_LE])
    intent = 1.0 if (lane < 1.0 and (-gap_trail) < APPROACH_M) else 0.0
    return np.array([x_e, v_e, lane, gap_trail, float(v_trail_next),
                     gap_lead, float(v_lead_next), intent], dtype=np.float64)


def integrate_action(action: float, v_prev: float, dt: float = DT, vmax: float = VMAX) -> float:
    """自车速度积分（被规划器与手算测试共用）。"""
    return float(np.clip(v_prev + float(action) * dt, 0.0, vmax))


def clamp_speeds(v_trail: torch.Tensor, v_lead: torch.Tensor, vmax: float = VMAX
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """把学习到的速度裁剪到物理可行范围（部署/展开时使用；训练目标本身在范围内）。"""
    return torch.clamp(v_trail, 0.0, vmax), torch.clamp(v_lead, 0.0, vmax)


def zero_obs(batch: int = 1) -> np.ndarray:
    return np.zeros((batch, OBS_DIM), dtype=np.float32)


def state_summary(obs: np.ndarray) -> Dict[str, float]:
    o = np.asarray(obs, dtype=np.float64)
    return {"x_e": float(o[I_XE]), "v_e": float(o[I_VE]), "lane": float(o[I_LE]),
            "gap_trail": float(o[I_XT]), "v_trail": float(o[4]),
            "gap_lead": float(o[I_XL]), "v_lead": float(o[6]), "intent": float(o[I_INTENT])}
