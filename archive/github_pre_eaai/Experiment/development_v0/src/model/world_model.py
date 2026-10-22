"""动作条件概率世界模型：GRU + MLP，预测下一状态分布（§7.4）。

接口：p_theta(s_{t+1:t+H} | h_t, u_{t:t+H-1})
- 递归单步预测 + 多步展开。
- 循环隐藏状态每 episode 按同一规则初始化（重置）；权重/优化器跨阶段保留。
- 学习器不接收 regime ID / 切换时刻 / 全局时间 / 文件名 / 随机种子。
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn


class WorldModel(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 192, min_std: float = 0.05,
                 obs_mean: np.ndarray | None = None, obs_scale: np.ndarray | None = None,
                 ego_kinematic: bool = True, dt: float = 0.2, vmax: float = 25.0):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.min_std = min_std
        # 自车纵向运动学先验（驾驶世界模型）：观测约定 obs[0]=x_e（ego 里程）、obs[1]=v_e。
        # x_e 无界且对并线决策无关（只有相对 gap 相关），模型对其逐点预测误差大；而自车速度/位置
        # 的运动学 v_e'=clip(v_e+a·dt), x_e'=x_e+v_e'·dt 是**精确已知**的，故 rollout 时用先验覆盖
        # 这两个维度，避免其预测误差在闭环多步展开中污染 GRU 隐藏状态（否则 planner 会学到反号动作）。
        self.ego_kinematic = ego_kinematic
        self.dt = dt
        self.vmax = vmax

        # 观测内部标准化：原始对象状态（ego 相对坐标：x_e 里程 0~几百米、速度 0~25、
        # gap_trail/gap_lead 有界 ~±50）对 MLP 解码器不可学习，内部一律在归一化空间训练/预测，
        # 外部接口仍保持原始单位（rollout 反归一化）。
        if obs_mean is None:
            obs_mean = np.zeros(obs_dim, dtype=np.float32)
            obs_scale = np.ones(obs_dim, dtype=np.float32)
            if obs_dim >= 8:  # 8 维 ego 相对观测（后接的标签维保持 mean=0/scale=1）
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

    def _norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_scale

    def _denorm(self, mean: torch.Tensor) -> torch.Tensor:
        return mean * self.obs_scale + self.obs_mean

    def forward(self, h: torch.Tensor, obs: torch.Tensor, act: torch.Tensor):
        """单步：输入原始 obs，返回 (h', next_mean_norm, next_logstd)；mean 在归一化空间。"""
        e = self.encoder(self._norm(obs))
        h_next = self.gru(e, h)
        out = self.decoder(torch.cat([h_next, act], dim=-1))
        mean, logstd = out.chunk(2, dim=-1)
        logstd = torch.clamp(logstd, min=np.log(self.min_std))
        return h_next, mean, logstd

    @torch.no_grad()
    def rollout(self, obs0: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """多步展开预测（支持批处理）。

        obs0: (obs_dim,) 或 (B, obs_dim)；actions: (H, act_dim) 或 (B, H, act_dim)。
        返回均值轨迹：(H+1, obs_dim) 或 (B, H+1, obs_dim)。
        """
        self.eval()
        obs = np.asarray(obs0, dtype=np.float32)
        act = np.asarray(actions, dtype=np.float32)
        squeeze = obs.ndim == 1
        if squeeze:
            obs = obs[None]
            act = act[None]
        B = obs.shape[0]
        h = torch.zeros(B, self.hidden)
        obs_t = torch.as_tensor(obs)
        act_t = torch.as_tensor(act)
        preds = [obs]
        for t in range(act_t.shape[1]):
            # 先捕获本步真实状态（覆盖用），再让模型预测下一状态。
            v_prev = obs_t[:, 1].clone()        # v_e
            x_prev = obs_t[:, 0].clone()        # x_e
            gap_t_prev = obs_t[:, 3].clone()    # gap_trail = x_e - x_trail
            gap_l_prev = obs_t[:, 5].clone()    # gap_lead  = x_lead - x_e
            h, mean_n, _ = self.forward(h, obs_t, act_t[:, t])
            obs_t = self._denorm(mean_n)  # 反归一化，供下一步作原始观测输入（确定性 rollout）
            if self.ego_kinematic:
                # 运动学先验：自车速度/位置与纵向 gap 由**精确**相对运动学给出，只有他车速度
                # （让行/巡航响应）与 lane/intent 来自模型。这样位置/间隙预测误差 = 速度误差×dt，
                # 不会随多步展开累积发散（否则 planner 会因预测偏差选出反号动作 → S=0）。
                a = act_t[:, t, 0]                      # (B,) 单维纵向加速度
                v_e = torch.clamp(v_prev + a * self.dt, 0.0, self.vmax)
                v_trail = obs_t[:, 4]                   # 模型预测的 trailing 速度（响应）
                v_lead = obs_t[:, 6]                    # 模型预测的 leading 速度（巡航）
                obs_t[:, 1] = v_e
                obs_t[:, 0] = x_prev + v_e * self.dt
                obs_t[:, 3] = gap_t_prev + (v_e - v_trail) * self.dt
                obs_t[:, 5] = gap_l_prev + (v_lead - v_e) * self.dt
            preds.append(obs_t.cpu().numpy())
        out = np.stack(preds, axis=1)  # (B, H+1, obs_dim)
        return out[0] if squeeze else out


def nll_loss(model: WorldModel, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
    """多步负对数似然（预登记预测损失，§8.2）。

    obs_seq: (B, T+1, obs_dim)；act_seq: (B, T, act_dim)。
    逐步 teacher-forcing 计算 Gaussian NLL。
    """
    B, T = act_seq.shape[0], act_seq.shape[1]
    h = torch.zeros(B, model.hidden, device=obs_seq.device)
    total = torch.zeros((), device=obs_seq.device)
    for t in range(T):
        h, mean_n, logstd = model(h, obs_seq[:, t], act_seq[:, t])
        target_n = model._norm(obs_seq[:, t + 1])
        # Gaussian NLL（对角，在归一化空间计算；与原始空间相差常数 log(scale)）
        inv_var = torch.exp(-2 * logstd)
        mse = (target_n - mean_n) ** 2 * inv_var
        nll = mse + 2 * logstd + np.log(2 * np.pi)
        total = total + nll.mean()
    return total / T
