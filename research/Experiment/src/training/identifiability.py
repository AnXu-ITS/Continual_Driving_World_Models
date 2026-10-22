"""可辨识性诊断（§7.5）：排除"不可辨识"造成的伪遗忘。

只回答一个问题：给定可观测历史，是否存在模型无法区分的 A/B 信息（部分可观测性）？
用"带标签上界 vs 无标签模型"的 NLL gap 度量。历史是否相对"当前状态"提供额外预测价值，
由 `predictive_adequacy.py` 的同样本诊断单独回答（二者是不同的科学问题，不再混用）。

修复（相对上一版）：
1. 数据按 episode 划分 train/test（先划分再切片，避免同 episode 泄漏）。
2. verdict 三态化：BROKEN（连带标签上界都未学会）/ UNIDENTIFIABLE（带标签上界显著更好）/
   INSUFFICIENT（其余，证据不足）。移除了上一版基于"有线索子组 vs 无线索子组平均 NLL"的
   `cue_helps`——该比较是两个难度不同的子总体，不能归因于"历史有效性"，且其 cue 会窥视
   预测起点之后的未来观测（时间权限错误）。
3. 检查模型本身是否学会（相对 delta=0 基线）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, OBS_DIM, ACT_DIM
from ..model.buffer import Segment
from ..model.world_model import WorldModel, conditional_nll, LEARNED_DIMS
from ..training.data import collect_transitions, group_by_episode, episodes_to_segments

VERDICT_UNIDENTIFIABLE = "存在不可辨识信息：带标签上界显著优于无标签模型，历史不足以完全区分 A/B。"
VERDICT_INSUFFICIENT = "证据不足：不能据当前数据断言历史足以区分 A/B，须补证据或分层，不可据此进入主比较。"
VERDICT_BROKEN = "模型/数据诊断未通过：连带标签上界都未学会有效预测，先修复模型/数据，不可进入主比较。"


@dataclass
class IdentifiabilityReport:
    nll_unlabeled: float      # 无标签（部署一致历史）模型 NLL
    nll_labeled_upper: float  # 带标签上界 NLL（obs 后拼 regime one-hot，仅诊断）
    baseline_nll: float       # delta=0 基线
    gap: float                # nll_unlabeled - nll_labeled_upper（>0 且大 = 有不可辨识信息）
    labeled_learned: bool
    unlabeled_learned: bool
    verdict: str


@dataclass
class _LabeledSegment:
    obs: np.ndarray
    act: np.ndarray
    label: int
    valid: np.ndarray


def _concat_label(seg: Segment, label: int) -> _LabeledSegment:
    oh = np.zeros((seg.obs.shape[0], 2), dtype=np.float32)
    oh[:, label] = 1.0
    return _LabeledSegment(np.concatenate([seg.obs, oh], axis=1), seg.act, label, seg.valid)


def _train(model, optimizer, segs: List[Segment], cfg, rng, epochs):
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)
    for _ in range(epochs):
        idx = rng.integers(0, len(segs), size=cfg.training.batch_size)
        obs = torch.as_tensor(np.stack([segs[i].obs for i in idx]), dtype=torch.float32)
        act = torch.as_tensor(np.stack([segs[i].act for i in idx]), dtype=torch.float32)
        mask = np.stack([segs[i].valid for i in idx])
        loss = conditional_nll(model, obs, act, burn_in=burn_in, valid_mask=mask)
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
        return float(conditional_nll(model, obs, act, burn_in=burn_in,
                                    valid_mask=np.stack([s.valid for s in segs])).item())


def _baseline_nll(model: WorldModel, segs: List[Segment], cfg) -> float:
    """delta=0 基线：预测 next=current（单位 std），只在学习维上。"""
    if not segs:
        return float("nan")
    dims = list(LEARNED_DIMS)
    total = 0.0
    n = 0
    for s in segs:
        obs_n = model._norm(torch.as_tensor(s.obs, dtype=torch.float32))
        for t in range(int(s.valid.sum())):
            cur = obs_n[t, dims]
            nxt = obs_n[t + 1, dims]
            total += float(torch.sum(0.5 * ((nxt - cur) ** 2 + np.log(2 * np.pi))).item())
            n += len(dims)
    return total / max(1, n)


def run_identifiability(env: RampMergeEnv, cfg: Config, seed: int = 0,
                        steps_per_regime: int = 2000) -> IdentifiabilityReport:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    eps_a = collect_transitions(env, "A", steps_per_regime, rng, env.max_steps)
    eps_b = collect_transitions(env, "B", steps_per_regime, rng, env.max_steps)
    eps_a = group_by_episode(eps_a)
    eps_b = group_by_episode(eps_b)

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
                                     False, False, VERDICT_BROKEN)

    # 无标签（部署一致历史）模型
    model_u = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_u = torch.optim.Adam(model_u.parameters(), lr=cfg.training.lr)
    _train(model_u, opt_u, [s for s, _ in tr_segs], cfg, rng,
           epochs=max(1, cfg.training.updates_per_phase // 20))

    # 带标签上界（obs 后拼 regime one-hot；仅用于识别不可辨识性，不进主比较）
    tr_l = [_concat_label(s, lab) for s, lab in tr_segs]
    te_l = [_concat_label(s, lab) for s, lab in te_segs]
    model_l = WorldModel(OBS_DIM + 2, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    opt_l = torch.optim.Adam(model_l.parameters(), lr=cfg.training.lr)
    _train(model_l, opt_l, tr_l, cfg, rng, epochs=max(1, cfg.training.updates_per_phase // 20))

    te_segs_only = [s for s, _ in te_segs]
    nll_u = _eval_nll(model_u, te_segs_only, cfg)
    nll_l = _eval_nll(model_l, te_l, cfg)
    base = _baseline_nll(model_u, te_segs_only, cfg)

    gap = nll_u - nll_l
    labeled_learned = (not np.isnan(base)) and (nll_l < base - 1e-3)
    unlabeled_learned = (not np.isnan(base)) and (nll_u < base - 1e-3)

    verdict = _verdict(gap, base, nll_l, labeled_learned)
    return IdentifiabilityReport(nll_u, nll_l, base, gap, labeled_learned,
                                 unlabeled_learned, verdict)


def _verdict(gap: float, base: float, nll_l: float, labeled_learned: bool) -> str:
    # 1) 连带标签上界都未学会 → 数据/模型诊断未通过
    if not labeled_learned:
        return VERDICT_BROKEN
    # 2) 带标签上界显著更好 → 存在不可辨识信息（部分可观测性）
    improvement = base - nll_l
    if improvement > 0 and gap > 0.5 * improvement:
        return VERDICT_UNIDENTIFIABLE
    # 3) 其余：不能据当前数据断言充分性
    return VERDICT_INSUFFICIENT
