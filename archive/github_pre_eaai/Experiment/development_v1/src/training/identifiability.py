"""可辨识性诊断（§7.5）：排除"不可辨识"造成的伪遗忘。

问题：若 A/B 在完全相同可观测历史 + 相同动作下结果不同且无反应线索，模型无法确定当前模式，
此时平均输出误差/高不确定性不全是遗忘。

修复：
1. 数据按 episode 划分 train/test（先划分再切片，避免片段重叠/同 episode 泄漏）。
2. verdict 三态化：有支持 / 证据不足 / 模型数据诊断未通过。小 gap 不再默认通过。
3. 检查两个模型本身是否学会预测（相对 delta=0 基线）。
4. 反应线索 = 自车已进入互动区（intent>0.5 且 gap 处于让行触发区），而非仅 intent flag。
5. 训练/评测使用与部署一致的历史接口（burn-in 编码）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, OBS_DIM, ACT_DIM, I_INTENT, I_XT, I_VT
from ..env.regimes import _yield_zone_m
from ..model.buffer import Segment
from ..model.world_model import WorldModel, conditional_nll, LEARNED_DIMS
from ..training.data import collect_transitions, group_by_episode, episodes_to_segments

VERDICT_SUPPORTED = "有支持：历史足以支持预测，可进入正式主比较。"
VERDICT_INSUFFICIENT = "证据不足：不能据当前数据断言历史足以区分 A/B，须补证据或分层，不可据此进入主比较。"
VERDICT_UNIDENTIFIABLE = "存在不可辨识信息：带标签上界显著优于无标签模型，历史不足以完全区分 A/B。"
VERDICT_BROKEN = "模型/数据诊断未通过：连带标签上界都未学会有效预测，先修复模型/数据，不可进入主比较。"


@dataclass
class IdentifiabilityReport:
    nll_unlabeled: float
    nll_labeled_upper: float
    nll_unlabeled_no_cue: float
    nll_unlabeled_has_cue: float
    baseline_nll: float
    gap: float                     # nll_unlabeled - nll_labeled（越大说明有不可辨识信息）
    labeled_learned: bool
    unlabeled_learned: bool
    cue_helps: bool
    verdict: str


@dataclass
class _LabeledSegment:
    obs: np.ndarray
    act: np.ndarray
    label: int                     # 0=A, 1=B


def _has_cue(obs: np.ndarray) -> bool:
    """已观察到他车响应线索：自车进入互动区（intent>0.5 且纵向间隙进入让行触发区）。"""
    intent = obs[:, I_INTENT]
    gap = obs[:, I_XT]
    yield_zone = _yield_zone_m(obs[:, I_VT])
    return bool(np.any((intent > 0.5) & (gap < yield_zone)))


def _concat_label(seg: Segment, label: int) -> _LabeledSegment:
    oh = np.zeros((seg.obs.shape[0], 2), dtype=np.float32)
    oh[:, label] = 1.0
    return _LabeledSegment(np.concatenate([seg.obs, oh], axis=1), seg.act, label)


def _train(model, optimizer, segs: List[Segment], cfg, rng, epochs):
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)
    for _ in range(epochs):
        idx = rng.integers(0, len(segs), size=cfg.training.batch_size)
        obs = torch.as_tensor(np.stack([segs[i].obs for i in idx]), dtype=torch.float32)
        act = torch.as_tensor(np.stack([segs[i].act for i in idx]), dtype=torch.float32)
        loss = conditional_nll(model, obs, act, burn_in=burn_in)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _eval_nll(model, segs: List[Segment], cfg) -> float:
    if not segs:
        return float("nan")
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)
    obs = torch.as_tensor(np.stack([s.obs for s in segs]), dtype=torch.float32)
    act = torch.as_tensor(np.stack([s.act for s in segs]), dtype=torch.float32)
    with torch.no_grad():
        return float(conditional_nll(model, obs, act, burn_in=burn_in).item())


def _baseline_nll(model: WorldModel, segs: List[Segment], cfg) -> float:
    """delta=0 基线：预测 next=current（单位 std），只在学习维上。"""
    if not segs:
        return float("nan")
    dims = list(LEARNED_DIMS)
    total = 0.0
    n = 0
    for s in segs:
        obs_n = model._norm(torch.as_tensor(s.obs, dtype=torch.float32))
        for t in range(s.act.shape[0]):
            cur = obs_n[t, dims]
            nxt = obs_n[t + 1, dims]
            total += float(torch.sum(0.5 * ((nxt - cur) ** 2 + np.log(2 * np.pi))).item())
            n += len(dims)
    return total / max(1, n)


def _collect_regime_segments(env: RampMergeEnv, regime: str, cfg: Config,
                             rng: np.random.Generator, steps: int):
    transitions = collect_transitions(env, regime, steps, rng, env.max_steps)
    return group_by_episode(transitions)


def run_identifiability(env: RampMergeEnv, cfg: Config, seed: int = 0,
                        steps_per_regime: int = 2000) -> IdentifiabilityReport:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    eps_a = _collect_regime_segments(env, "A", cfg, rng, steps_per_regime)
    eps_b = _collect_regime_segments(env, "B", cfg, rng, steps_per_regime)

    # 按 episode 配对 + 打乱切 train/test（避免片段重叠/同 episode 泄漏）
    labeled_eps = [(ep, 0) for ep in eps_a] + [(ep, 1) for ep in eps_b]
    rng.shuffle(labeled_eps)
    n_tr = int(len(labeled_eps) * cfg.identifiability.train_ratio)
    tr_eps, te_eps = labeled_eps[:n_tr], labeled_eps[n_tr:]

    tr_segs = [(s, lab) for ep, lab in tr_eps
               for s in episodes_to_segments([ep], rng, cfg.training.seq_len)]
    te_segs = [(s, lab) for ep, lab in te_eps
               for s in episodes_to_segments([ep], rng, cfg.training.seq_len)]
    if not tr_segs or not te_segs:
        return IdentifiabilityReport(float("nan"), float("nan"), float("nan"), float("nan"),
                                     float("nan"), float("nan"), False, False, False,
                                     VERDICT_BROKEN)

    # 1) 无标签模型（不进 regime 标签）
    model_u = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_u = torch.optim.Adam(model_u.parameters(), lr=cfg.training.lr)
    _train(model_u, opt_u, [s for s, _ in tr_segs], cfg, rng,
           epochs=max(1, cfg.training.updates_per_phase // 20))

    # 2) 带标签上界（obs 后拼 regime one-hot；仅用于识别不可辨识性，不进主比较）
    tr_l = [_concat_label(s, lab) for s, lab in tr_segs]
    te_l = [_concat_label(s, lab) for s, lab in te_segs]
    model_l = WorldModel(OBS_DIM + 2, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_l = torch.optim.Adam(model_l.parameters(), lr=cfg.training.lr)
    _train(model_l, opt_l, tr_l, cfg, rng, epochs=max(1, cfg.training.updates_per_phase // 20))

    te_segs_only = [s for s, _ in te_segs]
    te_no_cue = [s for s in te_segs_only if not _has_cue(s.obs)]
    te_has_cue = [s for s in te_segs_only if _has_cue(s.obs)]

    nll_u = _eval_nll(model_u, te_segs_only, cfg)
    nll_l = _eval_nll(model_l, te_l, cfg)
    nll_u_no_cue = _eval_nll(model_u, te_no_cue, cfg)
    nll_u_has_cue = _eval_nll(model_u, te_has_cue, cfg)
    base = _baseline_nll(model_u, te_segs_only, cfg)

    gap = nll_u - nll_l
    labeled_learned = (not np.isnan(base)) and (nll_l < base - 1e-3)
    unlabeled_learned = (not np.isnan(base)) and (nll_u < base - 1e-3)
    cue_helps = (not np.isnan(nll_u_has_cue)) and (nll_u_has_cue < nll_u_no_cue - 1e-3)

    verdict = _verdict(gap, base, nll_l, nll_u, labeled_learned, unlabeled_learned, cue_helps)
    return IdentifiabilityReport(nll_u, nll_l, nll_u_no_cue, nll_u_has_cue, base,
                                 gap, labeled_learned, unlabeled_learned, cue_helps, verdict)


def _verdict(gap: float, base: float, nll_l: float, nll_u: float,
             labeled_learned: bool, unlabeled_learned: bool, cue_helps: bool) -> str:
    # 1) 先看模型本身是否学会（连带标签上界都不行 → 数据/模型诊断未通过）
    if not labeled_learned:
        return VERDICT_BROKEN
    # 2) 带标签上界显著更好 → 历史不足以区分 A/B（存在不可辨识信息）
    improvement = base - nll_l
    if improvement > 0 and gap > 0.5 * improvement:
        return VERDICT_UNIDENTIFIABLE
    # 3) 无标签模型学到了，且响应线索确实降低误差 → 有支持
    if unlabeled_learned and cue_helps:
        return VERDICT_SUPPORTED
    # 4) 其余 → 证据不足
    return VERDICT_INSUFFICIENT
