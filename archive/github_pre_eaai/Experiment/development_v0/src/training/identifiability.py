"""可辨识性诊断（§7.5）：排除"不可辨识"造成的伪遗忘。

问题：若 A/B 在完全相同可观测历史 + 相同动作下结果不同且无反应线索，模型无法确定当前模式，
此时平均输出误差/高不确定性不全是遗忘。

方法：
1. 离线混合数据诊断——同一架构在含 A/B 的充分开发数据上训练（不给 A/B 标签），看历史是否足以预测。
2. 带模式标签的上界——仅用于识别不可辨识性，不进主比较。
3. 「尚无响应线索」vs「已有响应线索」分层报告。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, OBS_DIM, ACT_DIM, I_INTENT
from ..model.buffer import Segment, to_batch
from ..model.world_model import WorldModel, nll_loss


@dataclass
class IdentifiabilityReport:
    nll_unlabeled: float
    nll_labeled_upper: float
    nll_unlabeled_no_cue: float
    nll_unlabeled_has_cue: float
    gap: float                     # nll_unlabeled - nll_labeled（越大说明有不可辨识信息）
    verdict: str


@dataclass
class _LabeledSegment:
    obs: np.ndarray
    act: np.ndarray
    label: int                     # 0=A, 1=B


def _collect_regime(env: RampMergeEnv, regime: str, cfg: Config,
                    rng: np.random.Generator, steps: int):
    from ..training.trainer import transitions_to_segments
    transitions = []
    n = 0
    while n < steps:
        obs = env.reset(regime)
        for _ in range(env.max_steps):
            a = float(rng.choice(cfg.planner.accel_set))
            next_obs, done, _ = env.step(a)
            transitions.append((obs.copy(), a, next_obs.copy()))
            n += 1
            obs = next_obs
            if done:
                break
    return transitions_to_segments(transitions, rng, cfg.training.seq_len)


def _has_cue(obs: np.ndarray) -> bool:
    return bool(np.any(obs[:, I_INTENT] > 0.5))


def _concat_label(seg: Segment, label: int) -> _LabeledSegment:
    oh = np.zeros((seg.obs.shape[0], 2), dtype=np.float32)
    oh[:, label] = 1.0
    return _LabeledSegment(np.concatenate([seg.obs, oh], axis=1), seg.act, label)


def _train(model, optimizer, obs_list, act_list, cfg, rng, epochs):
    for _ in range(epochs):
        idx = rng.integers(0, len(obs_list), size=cfg.training.batch_size)
        obs = torch.as_tensor(np.stack([obs_list[i] for i in idx]), dtype=torch.float32)
        act = torch.as_tensor(np.stack([act_list[i] for i in idx]), dtype=torch.float32)
        loss = nll_loss(model, obs, act)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _eval_nll(model, obs_list, act_list) -> float:
    if not obs_list:
        return float("nan")
    obs = torch.as_tensor(np.stack(obs_list), dtype=torch.float32)
    act = torch.as_tensor(np.stack(act_list), dtype=torch.float32)
    with torch.no_grad():
        return float(nll_loss(model, obs, act).item())


def run_identifiability(env: RampMergeEnv, cfg: Config, seed: int = 0,
                        steps_per_regime: int = 2000) -> IdentifiabilityReport:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    segs_a = _collect_regime(env, "A", cfg, rng, steps_per_regime)
    segs_b = _collect_regime(env, "B", cfg, rng, steps_per_regime)

    # 把 (segment, label) 配对，打乱后切 train/test（避免 dataclass 含数组导致的 == 歧义）
    labeled = [(s, 0) for s in segs_a] + [(s, 1) for s in segs_b]
    rng.shuffle(labeled)
    n_tr = int(len(labeled) * cfg.identifiability.train_ratio)
    tr, te = labeled[:n_tr], labeled[n_tr:]

    # 1) 无标签模型（不进 regime 标签）
    model_u = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_u = torch.optim.Adam(model_u.parameters(), lr=cfg.training.lr)
    _train(model_u, opt_u, [s.obs for s, _ in tr], [s.act for s, _ in tr], cfg, rng,
           epochs=max(1, cfg.training.updates_per_phase // 20))

    # 2) 带标签上界（obs 后拼 regime one-hot；仅用于识别不可辨识性，不进主比较）
    tr_l = [_concat_label(s, lab) for s, lab in tr]
    te_l = [_concat_label(s, lab) for s, lab in te]
    model_l = WorldModel(OBS_DIM + 2, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_l = torch.optim.Adam(model_l.parameters(), lr=cfg.training.lr)
    _train(model_l, opt_l, [s.obs for s in tr_l], [s.act for s in tr_l], cfg, rng,
           epochs=max(1, cfg.training.updates_per_phase // 20))

    te_segs = [s for s, _ in te]
    te_no_cue = [s for s in te_segs if not _has_cue(s.obs)]
    te_has_cue = [s for s in te_segs if _has_cue(s.obs)]

    nll_u = _eval_nll(model_u, [s.obs for s in te_segs], [s.act for s in te_segs])
    nll_l = _eval_nll(model_l, [s.obs for s in te_l], [s.act for s in te_l])
    nll_u_no_cue = _eval_nll(model_u, [s.obs for s in te_no_cue], [s.act for s in te_no_cue])
    nll_u_has_cue = _eval_nll(model_u, [s.obs for s in te_has_cue], [s.act for s in te_has_cue])

    gap = nll_u - nll_l
    return IdentifiabilityReport(nll_u, nll_l, nll_u_no_cue, nll_u_has_cue, gap,
                                 _verdict(gap, nll_u_no_cue, nll_u_has_cue))


def _verdict(gap: float, no_cue: float, has_cue: float) -> str:
    if gap > 1.0:
        return ("存在不可辨识信息：带标签上界显著优于无标签模型，"
                "历史不足以完全区分 A/B；'无响应线索'阶段的高误差不应计为遗忘。")
    if (not np.isnan(has_cue)) and has_cue < no_cue:
        return ("可辨识性充分：已有响应线索的历史足以支持预测；"
                "无响应线索阶段的误差属输入支持不足，需分层报告。")
    return "可辨识性充分：历史足以支持预测，可进入正式主比较。"
