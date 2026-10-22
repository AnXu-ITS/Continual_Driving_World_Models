"""E4 RSSM-style 世界模型（**不是**完整 Dreamer）。

协议 §5（E4-LONG-WM-DESIGN-v1.0）
---------------------------------
    d_t = f_θ(d_{t-1}, z_{t-1}, a_{t-1})          # 确定性循环状态（GRU）
    p_θ(z_t | d_t)                                 # prior
    q_θ(z_t | d_t, e_θ(o_t))                       # posterior（只有过滤真实历史时用）
    (v̂_trail, v̂_lead)_{t+1} ~ SpeedHead_θ(d_t, z_t)

规模（协议 §5.3）
- 对象编码器 8→256→256 MLP；GRU hidden = 1024；随机 latent = 32 维对角高斯；
  prior/posterior 各 512 维前馈隐藏层；速度预测器 = 单个 512 维 ReLU 隐藏层 + 2 维均值/尺度；
  CBP 只作用于该 512 维隐藏层。参数量由代码计算（`param_count()`），不写死。

信息边界（协议 §2.3、§5.2）
- 未来分支**只用 prior**，不读任何未来真实观测。prior rollout 的输入只有
  `(d_t, z_t)` 与请求动作序列；未来真值只作为**标签**出现在损失比较处。
- `lane` 与 `intent` 由 `hybrid_transition` 的冻结确定性规则给出，永不反馈进潜在状态。
- 机制 ID / block ID / 种子 / 训练年龄 / 文件名从不进入模型输入。

损失（协议 §5.4）
    L = L_posterior_reconstruction + beta * L_KL + lambda_roll * L_prior_rollout
- 重构只针对明确学习变量（下一步 v_trail / v_lead）的高斯 NLL（含 1/2 与 log σ）。
- KL 在 scored（burn-in 之后的有效）步上取均值；默认 **不使用 free bits**（free_bits = 0）。
- prior rollout 从有效起点用 prior 自由展开 15 步，在 k ∈ {1, 5, 15} 处对同一学习变量取 NLL。
  起点状态对 posterior 图 `detach`（见 `protocol/method_diff.md`，与 DreamerV3 的 stop_grad 一致）。
- 对数尺度裁剪到 [log 0.05, log 25.0]（物理速度上界 25 m/s），显式写清。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .hybrid_transition import (LEARNED_DIMS, MAX_SCALE, MIN_SCALE, kinematics_step_np,
                                kinematics_step_torch)
from .replay import HISTORY_STEPS, OBS_DIM, SEG_STATES, SEG_TRANSITIONS
from .sumo_env import DT, VMAX

LOG2PI = float(math.log(2.0 * math.pi))


# --------------------------------------------------------------------------- #
# 配置与规范化
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    obs_dim: int = OBS_DIM
    act_dim: int = 1
    deter: int = 1024
    latent: int = 32
    enc_width: int = 256
    prior_hidden: int = 512
    pred_hidden: int = 512
    min_scale: float = MIN_SCALE
    max_scale: float = MAX_SCALE
    dt: float = DT
    vmax: float = VMAX
    rollout_steps: int = 15
    roll_horizons: Tuple[int, ...] = (1, 5, 15)
    roll_origin_stride: int = 5
    beta: float = 0.1
    lambda_roll: float = 1.0
    free_bits: float = 0.0

    @staticmethod
    def small() -> "ModelConfig":
        """单元测试/开发用极小配置（与正式骨干同结构，只缩宽度）。"""
        return ModelConfig(deter=64, latent=8, enc_width=32, prior_hidden=32, pred_hidden=32,
                           roll_origin_stride=10)

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


@dataclass
class NormStats:
    """固定规范化统计（只由 M0 训练数据/固定物理范围确定，训练中冻结）。"""

    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def physical_default() -> "NormStats":
        mean = np.array([100.0, 12.5, 0.5, 0.0, 12.5, 25.0, 12.5, 0.5], dtype=np.float32)
        scale = np.array([100.0, 12.5, 0.5, 20.0, 12.5, 25.0, 12.5, 0.5], dtype=np.float32)
        return NormStats(mean=mean, std=scale)

    @staticmethod
    def from_data(obs: np.ndarray, floor: float = 1e-2) -> "NormStats":
        x = np.asarray(obs, dtype=np.float64).reshape(-1, OBS_DIM)
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0), floor)
        return NormStats(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "NormStats":
        return NormStats(mean=np.asarray(d["mean"], dtype=np.float32),
                         std=np.asarray(d["std"], dtype=np.float32))


def particle_seed(eval_id: int, candidate_id: int, particle_id: int) -> int:
    """由 `(eval_id, candidate_id, particle_id)` 决定粒子随机流（协议 §5.5）。

    与模型、方法、checkpoint 无关：跨方法与检查点匹配。
    """
    h = hashlib.sha256(f"{int(eval_id)}:{int(candidate_id)}:{int(particle_id)}".encode("ascii"))
    return int.from_bytes(h.digest()[:8], "big") % (2 ** 31 - 1)


# --------------------------------------------------------------------------- #
# 深层初始化（供 fresh-weight 探针与 CBP 复现"初始同分布"）
# --------------------------------------------------------------------------- #
def init_linear_like_default(layer: nn.Linear, generator: Optional[torch.Generator] = None) -> None:
    """用 PyTorch `nn.Linear.reset_parameters` 的**同一分布**初始化：U(-1/√fan_in, 1/√fan_in)。

    CBP 的入权重重初始化要求"依初始同分布"，本函数就是该分布的定义处。
    """
    fan_in = int(layer.weight.shape[1])
    bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
    with torch.no_grad():
        layer.weight.uniform_(-bound, bound, generator=generator)
        if layer.bias is not None:
            layer.bias.uniform_(-bound, bound, generator=generator)


def linear_init_bound(layer: nn.Linear) -> float:
    fan_in = int(layer.weight.shape[1])
    return 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
class E4RSSM(nn.Module):
    """单一 RSSM-style 骨干（协议 §5：保持一个骨干，不做多骨干榜单）。"""

    def __init__(self, cfg: Optional[ModelConfig] = None,
                 norm: Optional[NormStats] = None,
                 seed: Optional[int] = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.norm_stats = norm or NormStats.physical_default()
        c = self.cfg

        self.register_buffer("obs_mean", torch.as_tensor(self.norm_stats.mean, dtype=torch.float32))
        self.register_buffer("obs_scale", torch.as_tensor(self.norm_stats.std, dtype=torch.float32))

        # 对象编码器：8 → 256 → 256
        self.encoder = nn.Sequential(
            nn.Linear(c.obs_dim, c.enc_width), nn.ReLU(),
            nn.Linear(c.enc_width, c.enc_width), nn.ReLU(),
        )
        # d_t = f(d_{t-1}, z_{t-1}, a_{t-1})
        self.gru = nn.GRUCell(c.latent + c.act_dim, c.deter)
        # prior p(z_t | d_t)
        self.prior_net = nn.Sequential(
            nn.Linear(c.deter, c.prior_hidden), nn.ReLU(),
            nn.Linear(c.prior_hidden, 2 * c.latent),
        )
        # posterior q(z_t | d_t, e_t)
        self.post_net = nn.Sequential(
            nn.Linear(c.deter + c.enc_width, c.prior_hidden), nn.ReLU(),
            nn.Linear(c.prior_hidden, 2 * c.latent),
        )
        # 速度预测器：Linear → ReLU → Linear（CBP 只作用于这一层）
        self.speed_hidden = nn.Linear(c.deter + c.latent, c.pred_hidden)
        self.speed_out = nn.Linear(c.pred_hidden, 2 * len(LEARNED_DIMS))

        # CBP 采集：仅当显式打开时，loss 前向才记录该隐藏层激活与有效 mask
        self.cbp_capture: bool = False
        self.last_cbp_stats: Optional[dict] = None

        if seed is not None:
            self.reset_parameters(seed=seed)

    # ---- 初始化 ----
    def reset_parameters(self, seed: int = 0) -> None:
        """按 PyTorch 默认同分布重新初始化全部参数（fresh-weight 参考/复现用）。"""
        g = torch.Generator().manual_seed(int(seed))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init_linear_like_default(m, generator=g)

    # ---- 形状/参数 ----
    @property
    def deter(self) -> int:
        return self.cfg.deter

    @property
    def latent(self) -> int:
        return self.cfg.latent

    def param_count(self) -> Dict[str, int]:
        def n(mod) -> int:
            return int(sum(p.numel() for p in mod.parameters()))
        total = int(sum(p.numel() for p in self.parameters()))
        return {
            "encoder": n(self.encoder), "gru": n(self.gru), "prior_net": n(self.prior_net),
            "post_net": n(self.post_net), "speed_hidden": n(self.speed_hidden),
            "speed_out": n(self.speed_out), "total": total,
        }

    # ---- 规范化 ----
    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_scale

    def denorm(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.obs_scale + self.obs_mean

    def _speed_index(self, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(list(LEARNED_DIMS), dtype=torch.long, device=device)

    def norm_speeds(self, x: torch.Tensor) -> torch.Tensor:
        """只对明确学习变量（v_trail / v_lead）做固定规范化。"""
        idx = self._speed_index(x.device)
        return (x - self.obs_mean[idx]) / self.obs_scale[idx]

    def denorm_speeds(self, x: torch.Tensor) -> torch.Tensor:
        idx = self._speed_index(x.device)
        return x * self.obs_scale[idx] + self.obs_mean[idx]

    # ---- 分布工具 ----
    def _split_params(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_scale = raw.chunk(2, dim=-1)
        log_scale = torch.clamp(log_scale, min=math.log(self.cfg.min_scale),
                                max=math.log(self.cfg.max_scale))
        return mean, log_scale

    @staticmethod
    def _sample(mean: torch.Tensor, log_scale: torch.Tensor,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """重参数化采样。generator 为 None 时用全局 torch RNG（训练侧）。

        调用方负责传入与张量同设备的 generator（见 ``MethodRunner.train_rng``）：
        一个 CPU generator 配 CUDA 张量会抛
        ``Expected a 'cuda' device type for generator but found 'cpu'``。
        """
        eps = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        return mean + torch.exp(log_scale) * eps

    def initial_state(self, batch: int, device: Optional[torch.device] = None
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.obs_mean.device
        return (torch.zeros(batch, self.deter, device=dev),
                torch.zeros(batch, self.latent, device=dev))

    # ---- 单步 ----
    def obs_step_params(self, d_prev: torch.Tensor, z_prev: torch.Tensor,
                        a_prev: torch.Tensor, obs_t: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (d_t, prior_raw, post_raw)；只读 `obs_t`（当前/过去），不读未来。"""
        e = self.encoder(self.norm(obs_t))
        d = self.gru(torch.cat([z_prev, a_prev], dim=-1), d_prev)
        return d, self.prior_net(d), self.post_net(torch.cat([d, e], dim=-1))

    def prior_step(self, d: torch.Tensor, z_prev: torch.Tensor, a_prev: torch.Tensor
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """未来分支：只用 prior，不接收任何观测。返回 (d_next, prior_raw)。"""
        d_next = self.gru(torch.cat([z_prev, a_prev], dim=-1), d)
        return d_next, self.prior_net(d_next)

    def speed_params(self, d: torch.Tensor, z: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """速度预测器。返回 (mean, scale, activation, pre_activation)。"""
        feat = torch.cat([d, z], dim=-1)
        pre = self.speed_hidden(feat)
        act = torch.relu(pre)
        raw = self.speed_out(act)
        mean = raw[:, : len(LEARNED_DIMS)]
        log_scale = torch.clamp(raw[:, len(LEARNED_DIMS):],
                                min=math.log(self.cfg.min_scale), max=math.log(self.cfg.max_scale))
        return mean, torch.exp(log_scale), act, pre

    # ------------------------------------------------------------------ #
    # 训练前向
    # ------------------------------------------------------------------ #
    def segment_masks(self, valid_step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """由 valid_step 推出 burn-in 与 scored mask（协议 §4.3/交接 §6.3）。

        burn-in = min(HISTORY_STEPS, L-1)，保证至少 1 个有效转移。
        """
        lengths = valid_step.sum(dim=1)
        burn = torch.clamp(lengths - 1, min=0)
        burn = torch.minimum(burn, torch.full_like(burn, HISTORY_STEPS))
        t_idx = torch.arange(valid_step.shape[1], device=valid_step.device)[None, :]
        scored = valid_step & (t_idx >= burn[:, None])
        return burn, scored

    def forward_segment(self, obs: torch.Tensor, actions: torch.Tensor,
                        valid_obs: torch.Tensor, valid_step: torch.Tensor,
                        generator: Optional[torch.Generator] = None) -> dict:
        """过滤真实历史，返回逐步 (d, z, prior/post 参数) 与 scored mask。"""
        B, T = actions.shape[0], actions.shape[1]
        device = obs.device
        d, z = self.initial_state(B, device)
        a_prev = torch.zeros(B, actions.shape[-1], device=device)

        d_list, z_list = [], []
        prior_raw_list, post_raw_list, speed_list = [], [], []
        for t in range(T):
            d_new, prior_raw, post_raw = self.obs_step_params(d, z, a_prev, obs[:, t])
            post_mean, post_log = self._split_params(post_raw)
            z_new = self._sample(post_mean, post_log, generator=generator)
            mean, scale, act, pre = self.speed_params(d_new, z_new)
            step_valid = valid_step[:, t]
            d = torch.where(step_valid[:, None], d_new, d)
            z = torch.where(step_valid[:, None], z_new, z)
            d_list.append(d_new)
            z_list.append(z_new)
            prior_raw_list.append(prior_raw)
            post_raw_list.append(post_raw)
            speed_list.append((mean, scale, act, pre))
            a_prev = actions[:, t]
        return {
            "d": d_list, "z": z_list, "prior_raw": prior_raw_list, "post_raw": post_raw_list,
            "speed": speed_list, "T": T,
        }

    def loss(self, batch: Dict[str, torch.Tensor],
             generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        """统一损失（协议 §5.4）。batch 张量形状见 `replay.segments_to_batch`。"""
        obs = batch["obs"]
        actions = batch["actions"]
        valid_obs = batch["valid_obs"]
        valid_step = batch["valid_step"]
        B, T = actions.shape[0], actions.shape[1]

        _, scored = self.segment_masks(valid_step)
        fwd = self.forward_segment(obs, actions, valid_obs, valid_step, generator=generator)

        # ---- posterior reconstruction：下一步 v_trail / v_lead 的高斯 NLL ----
        target_next = obs[:, 1:, LEARNED_DIMS]                    # (B, T, 2) 真实标签
        tgt = self.norm_speeds(target_next)
        post_terms, kl_terms, cnt = [], [], []
        for t in range(T):
            mean, scale, act, _ = fwd["speed"][t]
            m = self.norm_speeds(mean)
            resid = (tgt[:, t] - m) / scale
            nll = 0.5 * (resid ** 2 + LOG2PI) + torch.log(scale)
            post_terms.append(nll)
            post_mean, post_log = self._split_params(fwd["post_raw"][t])
            prior_mean, prior_log = self._split_params(fwd["prior_raw"][t])
            # KL(q||p) = log(σ_p/σ_q) + (σ_q² + (μ_q-μ_p)²) / (2 σ_p²) - 1/2 >= 0
            kl = (prior_log - post_log
                  + (torch.exp(2 * post_log) + (post_mean - prior_mean) ** 2)
                  / (2 * torch.exp(2 * prior_log)) - 0.5)
            if self.cfg.free_bits > 0:
                kl = torch.clamp(kl, min=self.cfg.free_bits)
            kl_terms.append(kl)
            cnt.append(scored[:, t].float())
        post_nll = torch.stack(post_terms, dim=1)                 # (B, T, 2)
        kl_all = torch.stack(kl_terms, dim=1)                     # (B, T, latent)
        cnt_all = torch.stack(cnt, dim=1)                         # (B, T)
        L_post = _masked_mean(post_nll, cnt_all[:, :, None])
        L_kl = _masked_mean(kl_all, cnt_all[:, :, None])
        n_valid_targets = int(cnt_all.sum().item()) * len(LEARNED_DIMS)

        # CBP 唯一允许读取激活的位置：本次训练 batch 的真实有效（scored）时间位置
        if self.cbp_capture:
            self.last_cbp_stats = {
                "activation": torch.stack([fwd["speed"][t][2] for t in range(T)], dim=1),
                "valid": (cnt_all > 0),
            }

        # ---- prior rollout：只用 prior，在 k ∈ {1,5,15} 处对学习变量取 NLL ----
        L_roll, roll_gap_err, n_roll = self._prior_rollout_loss(fwd, obs, actions, scored,
                                                               valid_obs, valid_step,
                                                               generator=generator)

        total = L_post + self.cfg.beta * L_kl + self.cfg.lambda_roll * L_roll
        return {
            "total": total, "posterior_reconstruction": L_post, "kl": L_kl,
            "prior_rollout": L_roll, "prior_rollout_gap_mae_m": roll_gap_err,
            "valid_targets": torch.tensor(float(n_valid_targets)),
            "rollout_targets": torch.tensor(float(n_roll)),
        }

    def _prior_rollout_loss(self, fwd: dict, obs: torch.Tensor, actions: torch.Tensor,
                            scored: torch.Tensor, valid_obs: torch.Tensor,
                            valid_step: torch.Tensor,
                            generator: Optional[torch.Generator] = None):
        """从有效起点用 prior 自由展开；**不读任何未来真实观测作为输入**。

        随机数来自调用方传入的 per-runner generator（默认全局 RNG 仅用于一次性诊断），
        因此 R 与 C 在 rho=0 时消费完全相同的随机流。
        """
        B, T = actions.shape[0], actions.shape[1]
        H = int(self.cfg.rollout_steps)
        horizons = [k for k in self.cfg.roll_horizons if k <= H]
        stride = max(1, int(self.cfg.roll_origin_stride))
        origins = [t for t in range(T) if t % stride == 0]
        terms: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        gap_errs: List[torch.Tensor] = []
        n_roll = 0
        for t in origins:
            sel = scored[:, t]
            if not bool(sel.any()):
                continue
            d0 = fwd["d"][t].detach()
            z0 = fwd["z"][t].detach()
            obs_t = obs[:, t]
            d, z = d0, z0
            gap_pred: Optional[torch.Tensor] = None
            gap_true: Optional[torch.Tensor] = None
            reached_h = False
            for k in range(1, H + 1):
                idx = t + k
                if idx >= T:
                    break
                a_prev = actions[:, idx - 1]
                d, prior_raw = self.prior_step(d, z, a_prev)
                pmean, plog = self._split_params(prior_raw)
                z = self._sample(pmean, plog, generator=generator)
                mean, scale, act, pre = self.speed_params(d, z)
                m = self.norm_speeds(mean)
                if k in horizons:
                    valid_k = sel & valid_step[:, idx - 1] & valid_obs[:, idx]
                    tgt = self.norm_speeds(obs[:, idx, LEARNED_DIMS])
                    resid = (tgt - m) / scale
                    nll = 0.5 * (resid ** 2 + LOG2PI) + torch.log(scale)
                    terms.append(nll * valid_k[:, None].float())
                    masks.append(valid_k.float())
                    n_roll += int(valid_k.sum().item()) * len(LEARNED_DIMS)
                # 诊断：用共享运动学把预测速度推进成 gap（不计入损失）
                v_trail = mean[:, 0].detach()
                v_lead = mean[:, 1].detach()
                obs_t = kinematics_step_torch(obs_t, v_trail, v_lead, a_prev,
                                              dt=self.cfg.dt, vmax=self.cfg.vmax)
                if k == H:
                    gap_pred = obs_t[:, 3]
                    gap_true = obs[:, idx, 3]
                    reached_h = True
            if reached_h:
                gap_errs.append(torch.abs(gap_pred - gap_true).mean())
        if not terms:
            zero = torch.zeros((), device=obs.device)
            return zero, zero.detach(), 0
        num = torch.stack(terms, dim=0).sum(dim=0)
        den = torch.stack(masks, dim=0).sum(dim=0)[:, None]
        L_roll = (num / den.clamp_min(1.0)).mean()
        gap_mae = torch.stack(gap_errs).mean() if gap_errs else torch.zeros((), device=obs.device)
        return L_roll, gap_mae.detach(), n_roll

    # ------------------------------------------------------------------ #
    # 评价 / 规划：K 个 prior 粒子
    # ------------------------------------------------------------------ #
    @property
    def device(self) -> torch.device:
        return self.obs_mean.device

    def _generator(self, seed: int) -> torch.Generator:
        g = torch.Generator(device=self.device.type)
        g.manual_seed(int(seed))
        return g

    @torch.no_grad()
    def encode_history(self, obs_hist: np.ndarray, act_hist: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """用真实历史做 posterior 过滤，返回 (d, z)。**只读历史，不读未来。**

        编码真实历史时取 **posterior 均值**（确定性）：这样评价/规划不消耗任何 RNG，
        同一历史在所有候选/粒子/方法/检查点之间共享同一潜在状态；每粒子随机性只存在于
        未来 prior 展开，且由 `(eval_id, candidate_id, particle_id)` 唯一决定。
        """
        was_training = self.training
        self.eval()
        dev = self.device
        obs = torch.as_tensor(np.asarray(obs_hist, dtype=np.float32), device=dev)[None]
        act = torch.as_tensor(np.asarray(act_hist, dtype=np.float32), device=dev)
        if act.ndim == 1:
            act = act[:, None]
        act = act[None]
        d, z = self.initial_state(1, dev)
        a_prev = torch.zeros(1, self.cfg.act_dim, device=dev)
        for t in range(act.shape[1]):
            d_new, _, post_raw = self.obs_step_params(d, z, a_prev, obs[:, t])
            pm, _pl = self._split_params(post_raw)
            z = pm
            d = d_new
            a_prev = act[:, t]
        if was_training:
            self.train(True)
        return d, z

    @torch.no_grad()
    def prior_particle_speeds(self, d0: torch.Tensor, z0: torch.Tensor, actions: np.ndarray,
                              n_particles: int, seeds: Sequence[int]) -> np.ndarray:
        """从同一 (d0,z0) 出发，用 prior 展开 H 步；返回粒子速度 (P, H+1, 2)。

        `speeds[:, 0]` 置零（起点真实速度由调用方给出）。每个粒子的随机流由 `seeds[p]`
        决定；逐个粒子顺序调用与批量维度调用给出完全相同的数值。
        """
        was_training = self.training
        self.eval()
        act = np.asarray(actions, dtype=np.float32)
        if act.ndim == 1:
            act = act[:, None]
        H = act.shape[0]
        if len(seeds) != n_particles:
            raise ValueError("seeds 长度必须等于粒子数")
        spe = np.zeros((n_particles, H + 1, len(LEARNED_DIMS)), dtype=np.float32)
        dev = self.device
        for p in range(n_particles):
            g = self._generator(int(seeds[p]))
            d, z = d0.clone(), z0.clone()
            for k in range(H):
                a = torch.as_tensor(act[k][None], dtype=torch.float32, device=dev)
                d, prior_raw = self.prior_step(d, z, a)
                pm, pl = self._split_params(prior_raw)
                z = self._sample(pm, pl, generator=g)
                mean, _, _, _ = self.speed_params(d, z)
                spe[p, k + 1] = mean.clamp(0.0, self.cfg.vmax)[0].cpu().numpy()
        if was_training:
            self.train(True)
        return spe

    def _state_traj_from_speeds(self, obs_now: np.ndarray, actions: np.ndarray,
                                speeds: np.ndarray) -> np.ndarray:
        """用共享运动学把粒子速度推进成完整状态轨迹 (H+1, 8)。"""
        act = np.asarray(actions, dtype=np.float32)
        if act.ndim == 1:
            act = act[:, None]
        H = act.shape[0]
        traj = np.zeros((H + 1, OBS_DIM), dtype=np.float32)
        traj[0] = obs_now
        st = np.asarray(obs_now, dtype=np.float64).copy()
        for k in range(H):
            st = kinematics_step_np(st, float(speeds[k + 1, 0]), float(speeds[k + 1, 1]),
                                    float(act[k, 0]))
            traj[k + 1] = st
        return traj

    @torch.no_grad()
    def predict_candidates(self, obs_hist: np.ndarray, act_hist: np.ndarray,
                           candidate_actions: np.ndarray, n_particles: int, eval_id: int,
                           candidate_ids: Optional[Sequence[int]] = None
                           ) -> Dict[str, np.ndarray]:
        """对 C 个候选动作序列做 K 粒子 prior 展开（协议 §5.5）。

        - 每个候选的粒子随机流由 `(eval_id, candidate_id, particle_id)` 决定；
          `candidate_ids` 用于在只取候选子集时保持**同一候选编号**（默认 0..C-1）；
        - 返回粒子平均轨迹 `mean_traj (C, H+1, 8)`，主 gap 误差与 MPC 代价都用它；
        - 真实历史编码只做一次，各分支互不污染（候选/粒子之间不共享可变状态）；
        - 不改变训练 RNG：全部随机数来自按 `(eval_id, c, p)` 构造的独立 generator。
        """
        was_training = self.training
        self.eval()
        obs_hist = np.asarray(obs_hist, dtype=np.float32)
        act_hist = np.asarray(act_hist, dtype=np.float32)
        d0, z0 = self.encode_history(obs_hist, act_hist)
        obs_now = obs_hist[-1]
        cand = np.asarray(candidate_actions, dtype=np.float32)   # (C, H, 1)
        C, H = cand.shape[0], cand.shape[1]
        ids = list(range(C)) if candidate_ids is None else [int(i) for i in candidate_ids]
        if len(ids) != C:
            raise ValueError("candidate_ids 长度必须与候选数一致")
        mean_traj = np.zeros((C, H + 1, OBS_DIM), dtype=np.float32)
        part_traj = np.zeros((C, n_particles, H + 1, OBS_DIM), dtype=np.float32)
        part_speeds = np.zeros((C, n_particles, H + 1, len(LEARNED_DIMS)), dtype=np.float32)
        for c in range(C):
            seeds = [particle_seed(eval_id, ids[c], p) for p in range(n_particles)]
            spe = self.prior_particle_speeds(d0, z0, cand[c], n_particles, seeds)
            part_speeds[c] = spe
            for p in range(n_particles):
                part_traj[c, p] = self._state_traj_from_speeds(obs_now, cand[c], spe[p])
            mean_traj[c] = part_traj[c].mean(axis=0)
        if was_training:
            self.train(True)
        return {"mean_traj": mean_traj, "particle_traj": part_traj, "particle_speeds": part_speeds}

    @torch.no_grad()
    def rollout_from_history(self, obs_hist: np.ndarray, act_hist: np.ndarray,
                             future_actions: np.ndarray, n_particles: int = 1,
                             eval_id: int = 0, candidate_id: int = 0
                             ) -> Dict[str, np.ndarray]:
        """单条真实历史 + 单个动作序列的粒子展开（预测面板用）。"""
        cand = np.asarray(future_actions, dtype=np.float32)[None]
        out = self.predict_candidates(obs_hist, act_hist, cand, n_particles, eval_id,
                                      candidate_ids=[int(candidate_id)])
        return {k: v[0] for k, v in out.items()}

    # ---- CBP 采集（唯一读取激活的位置）----
    def capture_cbp_stats(self, enable: bool = True) -> None:
        self.cbp_capture = bool(enable)
        if not enable:
            self.last_cbp_stats = None


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """按有效元素平均（协议 §5.4：各项按有效元素平均）。"""
    m = mask.to(x.dtype)
    denom = m.sum().clamp_min(1.0)
    return (x * m).sum() / denom


# --------------------------------------------------------------------------- #
# 便捷构造
# --------------------------------------------------------------------------- #
def build_model(cfg: Optional[ModelConfig] = None, norm: Optional[NormStats] = None,
                seed: Optional[int] = None) -> E4RSSM:
    return E4RSSM(cfg=cfg, norm=norm, seed=seed)


def state_hash(model: nn.Module) -> str:
    """模型 + 全部 buffer 的参数 hash（仅用于对拍，不用于训练）。"""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def named_parameter_hash(model: nn.Module, names: Sequence[str]) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for n in names:
        h.update(n.encode("utf-8"))
        h.update(np.ascontiguousarray(sd[n].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


if __name__ == "__main__":  # pragma: no cover
    import json
    m = E4RSSM()
    print(json.dumps({"config": m.cfg.to_dict(), "params": m.param_count()},
                     ensure_ascii=False, indent=2))
