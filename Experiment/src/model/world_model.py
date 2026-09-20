"""动作条件概率世界模型：GRU + MLP，预测下一状态分布（§7.4）。

统一转移接口（修复：预测评价与部署使用同一套预测）：
- 单一 :meth:`transition` 返回「部署预测」：自车速度/位置/纵向间隙由精确相对运动学覆盖，
  只有他车速度（让行/巡航响应）与 lane/intent 来自模型。
- 离线损失、规划 rollout、自由滚动、分支审计全部调用同一 :meth:`transition`，不再存在
  "被覆盖输出头仍计入离线损失" 的分叉。

真实历史接口（修复：规划不再丢弃观测历史）：
- :meth:`encode_history` 用真实观测/动作前缀编码循环状态 h。
- :meth:`rollout` 接受 h0；规划时每个候选从同一历史状态副本出发，分支互不污染。
- 训练/离线评测/规划/排序共用相同历史长度、burn-in 与 reset 规则。

指标拆分（修复：teacher-forced 条件项与自由滚动分开命名）：
- :func:`conditional_nll`：对真正学习的随机交互变量（v_trail / v_lead）的**正确缩放**
  条件 Gaussian NLL（含 1/2）。这是 teacher-forced 单步条件项；在合适自回归定义下对应
  轨迹联合条件似然，但不是自由滚动误差。
- :func:`free_roll_error`：从同一真实历史出发，对部署模型做 H 步自由滚动，报速度/间隙/
  交互轨迹误差。
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# 观测布局（与 env.toy_env.OBS_NAMES 一致）：
#   0 x_e(里程) 1 v_e 2 l_e 3 gap_trail 4 v_trail 5 gap_lead 6 v_lead 7 merge_intent
I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT = range(8)

# 运动学覆盖维（确定性：由动作 + 上一步状态 + 他车预测速度推出，不虚构独立高斯密度）
KINEMATIC_DIMS: Tuple[int, ...] = (I_XE, I_VE, I_XT, I_XL)

# 真正学习的随机交互变量（规划代价经 gap_trail/gap_lead 只依赖 v_trail / v_lead）
LEARNED_DIMS: Tuple[int, ...] = (I_VT, I_VL)

# 半确定标志维（l_e / intent）：不作为主预测指标，部署中按确定性规则产生（见 _apply_flags）
FLAG_DIMS: Tuple[int, ...] = (I_LE, I_INTENT)

# 并线意图判定距离（与 env 的 APPROACH_M 一致）：自车距 trailing 后方 < APPROACH_M 视为有并线意图。
# 这是场景的"已知控制条件"，部署转移用它确定性推导 intent，避免无监督网络输出反馈到循环状态。
APPROACH_M = 10.0


class WorldModel(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 192, min_std: float = 0.05,
                 obs_mean: np.ndarray | None = None, obs_scale: np.ndarray | None = None,
                 ego_kinematic: bool = True, dt: float = 0.2, vmax: float = 25.0):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.min_std = min_std
        self.ego_kinematic = ego_kinematic
        self.dt = dt
        self.vmax = vmax

        if obs_mean is None:
            obs_mean = np.zeros(obs_dim, dtype=np.float32)
            obs_scale = np.ones(obs_dim, dtype=np.float32)
            if obs_dim >= 8:
                obs_mean[:8] = [100.0, 12.5, 0.5, 0.0, 12.5, 25.0, 12.5, 0.5]
                obs_scale[:8] = [100.0, 12.5, 0.5, 20.0, 12.5, 25.0, 12.5, 0.5]
        self.register_buffer("obs_mean", torch.as_tensor(np.asarray(obs_mean, dtype=np.float32)))
        self.register_buffer("obs_scale", torch.as_tensor(np.asarray(obs_scale, dtype=np.float32)))

        self.encoder = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.decoder = nn.Sequential(
            nn.Linear(hidden + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * obs_dim),
        )

    # ---- 归一化 ---- #
    def _norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_scale

    def _denorm(self, mean: torch.Tensor) -> torch.Tensor:
        return mean * self.obs_scale + self.obs_mean

    # ---- 单步（原始，未覆盖）---- #
    def forward(self, h: torch.Tensor, obs: torch.Tensor, act: torch.Tensor):
        """单步：输入原始 obs，返回 (h', next_mean_norm, next_logstd)；mean 在归一化空间。"""
        e = self.encoder(self._norm(obs))
        h_next = self.gru(e, h)
        out = self.decoder(torch.cat([h_next, act], dim=-1))
        mean, logstd = out.chunk(2, dim=-1)
        logstd = torch.clamp(logstd, min=np.log(self.min_std))
        return h_next, mean, logstd

    # ---- 运动学先验（统一转移的确定性部分）---- #
    def _apply_kinematics(self, obs_prev: torch.Tensor, mean_raw: torch.Tensor,
                          act: torch.Tensor) -> torch.Tensor:
        """用精确相对运动学覆盖自车速度/位置/纵向间隙，返回部署后的 next mean（原始空间）。"""
        v_prev = obs_prev[:, I_VE].clone()
        x_prev = obs_prev[:, I_XE].clone()
        gap_t_prev = obs_prev[:, I_XT].clone()
        gap_l_prev = obs_prev[:, I_XL].clone()
        a = act[:, 0]
        v_e = torch.clamp(v_prev + a * self.dt, 0.0, self.vmax)
        v_trail = mean_raw[:, I_VT]   # 模型预测的 trailing 速度（响应）
        v_lead = mean_raw[:, I_VL]    # 模型预测的 leading 速度（巡航）
        out = mean_raw.clone()
        out[:, I_VE] = v_e
        out[:, I_XE] = x_prev + v_e * self.dt
        out[:, I_XT] = gap_t_prev + (v_e - v_trail) * self.dt
        out[:, I_XL] = gap_l_prev + (v_lead - v_e) * self.dt
        return out

    def _apply_flags(self, obs_prev: torch.Tensor, mean_raw: torch.Tensor) -> torch.Tensor:
        """标志维（l_e / intent）的确定性来源（修复：不再用无监督网络输出反馈循环状态）。

        - l_e(2)：纵向动作空间下 lane 状态在 H 步内不可被模型命令改变 → 保留上一步观测值。
          这是模型近似：并线完成（merge dwell）超出 H 步纵向展开的建模范围。
        - intent(7)：已知控制条件 → 由预测 gap_trail 与 l_e 按 env 规则确定性推导，
          语义与 toy/SUMO 的 _update_intent / _merge_intent 一致。
        """
        out = mean_raw.clone()
        l_e = obs_prev[:, I_LE].clone()
        out[:, I_LE] = l_e
        out[:, I_INTENT] = ((l_e < 1.0) & (-out[:, I_XT] < APPROACH_M)).to(torch.float32)
        return out

    def transition(self, h: torch.Tensor, obs: torch.Tensor, act: torch.Tensor):
        """统一单步部署转移。返回 (h_next, deployed_next_mean_raw, logstd_norm)。"""
        h_next, mean_n, logstd = self.forward(h, obs, act)
        mean_raw = self._denorm(mean_n)
        if self.ego_kinematic:
            mean_raw = self._apply_kinematics(obs, mean_raw, act)
        mean_raw = self._apply_flags(obs, mean_raw)
        return h_next, mean_raw, logstd

    # ---- 真实历史编码 ---- #
    @torch.no_grad()
    def encode_history(self, obs_seq, act_seq) -> torch.Tensor:
        """用真实观测/动作前缀编码循环状态 h。

        obs_seq: (H+1, obs_dim)；act_seq: (H, act_dim)。返回 h: (1, hidden)。
        """
        self.eval()
        obs = torch.as_tensor(np.asarray(obs_seq, dtype=np.float32))
        act = torch.as_tensor(np.asarray(act_seq, dtype=np.float32))
        if obs.ndim == 2:
            obs = obs[None]                              # (1, H+1, dim)
            if act.ndim == 1:
                act = act[None, :, None]                 # (1, H, 1)
            else:
                act = act[None]                          # (1, H, act_dim)
        B = obs.shape[0]
        h = torch.zeros(B, self.hidden, device=obs.device)
        for t in range(act.shape[1]):
            h, _, _ = self.forward(h, obs[:, t], act[:, t])
        return h

    # ---- 多步展开（部署）---- #
    @torch.no_grad()
    def rollout(self, obs0: np.ndarray, actions: np.ndarray,
                h0: Optional[torch.Tensor] = None) -> np.ndarray:
        """部署多步展开（支持批处理 + 指定初始隐藏状态）。

        obs0: (obs_dim,) 或 (B, obs_dim)；actions: (H, act_dim) 或 (B, H, act_dim)。
        h0: (B, hidden) 或 (1, hidden)；None 表示零初始化。
        返回部署均值轨迹：(H+1, obs_dim) 或 (B, H+1, obs_dim)。
        """
        self.eval()
        obs = np.asarray(obs0, dtype=np.float32)
        act = np.asarray(actions, dtype=np.float32)
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs[None]
            act = act[None]
        B = obs.shape[0]
        if h0 is None:
            h = torch.zeros(B, self.hidden)
        else:
            h = h0.to(dtype=torch.float32).expand(B, -1).contiguous().clone()
        obs_t = torch.as_tensor(obs)
        act_t = torch.as_tensor(act)
        preds = [obs]
        for t in range(act_t.shape[1]):
            h, obs_t, _ = self.transition(h, obs_t, act_t[:, t])
            preds.append(obs_t.cpu().numpy())
        out = np.stack(preds, axis=1)  # (B, H+1, obs_dim)
        return out[0] if squeeze else out

    def rollout_from_history(self, obs_hist, act_hist, actions: np.ndarray) -> np.ndarray:
        """从真实历史编码 h，再对当前状态做部署展开（单条，供规划/审计复用）。"""
        h = self.encode_history(obs_hist, act_hist)
        obs_now = np.asarray(obs_hist, dtype=np.float32)[-1]
        return self.rollout(obs_now, actions, h0=h)


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def conditional_nll(model: WorldModel, obs_seq: torch.Tensor, act_seq: torch.Tensor,
                    burn_in: int = 0, dims: Sequence[int] = LEARNED_DIMS,
                    valid_mask=None) -> torch.Tensor:
    """条件（teacher-forced）Gaussian NLL，正确缩放（含 1/2）。

    obs_seq: (B, T+1, obs_dim)；act_seq: (B, T, act_dim)。
    burn_in: 前 burn_in 步只编码历史、不计算损失（与部署历史长度一致）。
    dims: 只对真正学习的随机交互变量计算 NLL（运动学维是确定性量，不虚构高斯密度）。
    """
    B, T = act_seq.shape[0], act_seq.shape[1]
    h = torch.zeros(B, model.hidden, device=obs_seq.device)
    total = torch.zeros((), device=obs_seq.device)
    valid = torch.ones((B, T), dtype=torch.bool, device=obs_seq.device) if valid_mask is None else torch.as_tensor(valid_mask, dtype=torch.bool, device=obs_seq.device)
    lengths = valid.sum(1)
    burn = torch.minimum(torch.full_like(lengths, burn_in), (lengths - 1).clamp_min(0))
    per_sample = torch.zeros(B, device=obs_seq.device)
    counts = torch.zeros(B, device=obs_seq.device)
    dims = list(dims)
    for t in range(T):
        h_next, deployed_mean_raw, logstd = model.transition(h, obs_seq[:, t], act_seq[:, t])
        h = torch.where(valid[:, t, None], h_next, h)
        mean_n = model._norm(deployed_mean_raw)
        target_n = model._norm(obs_seq[:, t + 1])
        # 标准标量高斯 NLL = 0.5 * (log(2π) + 2 logσ + (x-μ)^2/σ^2)
        inv_var = torch.exp(-2 * logstd[:, dims])
        mse = (target_n[:, dims] - mean_n[:, dims]) ** 2 * inv_var
        nll = 0.5 * (mse + 2 * logstd[:, dims] + np.log(2 * np.pi))
        scored = valid[:, t] & (t >= burn)
        per_sample = per_sample + torch.where(scored, nll.mean(1), 0.0)
        counts = counts + scored
    if not (counts > 0).all():
        raise ValueError("Every training segment must have a valid target")
    return (per_sample / counts).mean()


@torch.no_grad()
def free_roll_error(model: WorldModel, obs_hist, act_hist, actions: np.ndarray,
                    ref_obs_seq: np.ndarray,
                    dims: Sequence[int] = (I_VE, I_XT, I_XL, I_VT, I_VL)) -> dict:
    """从同一真实历史出发的 H 步自由滚动误差（部署接口一致）。

    返回 dict: {'rmse': 各维 RMSE 数组, 'rmse_mean': 平均 RMSE, 'H': 步数}。
    """
    model.eval()
    obs_now = np.asarray(obs_hist, dtype=np.float32)[-1]
    h = model.encode_history(obs_hist, act_hist)
    pred = model.rollout(obs_now, actions, h0=h)          # (H+1, obs_dim)
    ref = np.asarray(ref_obs_seq, dtype=np.float32)       # (H+1, obs_dim)
    H = min(pred.shape[0], ref.shape[0]) - 1
    if H <= 0:
        return {"rmse": np.zeros(len(dims), dtype=np.float32), "rmse_mean": float("nan"), "H": 0}
    err = pred[1:H + 1] - ref[1:H + 1]                    # (H, obs_dim)
    rmse = np.sqrt(np.mean(err[:, list(dims)] ** 2, axis=0))
    # 主预测指标 E_gap（部署接口一致，§6.2）：前后间隙的 H 步平均绝对误差，单位米。
    # 分母 = 2×|T_i|（trail+lead 两维 × 有效预测步），终止遮罩由 ref 有效步数 T_i 决定。
    gap_mae = float(np.mean(np.abs(err[:, [I_XT, I_XL]])))
    return {"rmse": rmse, "rmse_mean": float(np.mean(rmse)), "H": H, "gap_mae": gap_mae,
            "trail_gap_mae": float(np.mean(np.abs(err[:, I_XT]))),
            "lead_gap_mae": float(np.mean(np.abs(err[:, I_XL])))}
