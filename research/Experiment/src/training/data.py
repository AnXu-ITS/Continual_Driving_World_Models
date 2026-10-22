"""Episode 感知的数据记录与切片（修复：不再跨 reset 拼接、使用真实 next_obs）。

- 采集时保留 episode_id / step_id / obs / action / next_obs / terminated / truncated。
- 只在同一 episode 内构造有效窗口；目标使用每条记录真实保存的 next_obs。
- 不足长 episode 和尾部保留并用 valid mask 标记；先按 episode 划分集合，再在各集合内切窗口。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..model.buffer import Segment


@dataclass
class Transition:
    episode_id: int | str
    step_id: int
    obs: np.ndarray
    action: float
    next_obs: np.ndarray
    terminated: bool      # 内容性终止（merged/collision/tailgate）
    truncated: bool       # 时间截断（timeout 且非内容性终止）


@dataclass
class CoverageReport:
    n_transitions: int
    n_episodes: int
    n_episodes_usable: int      # 至少含一个 transition 的 episode
    n_episodes_excluded: int    # 空 episode 被排除
    n_windows: int
    n_terminated: int           # 内容性终止的 transition 数
    n_truncated: int
    n_padded_windows: int = 0
    n_valid_transitions_in_windows: int = 0


def collect_transitions(env, regime: str, steps: int, rng: np.random.Generator,
                        max_episode_steps: int = 150,
                        episode_id_start: int = 0,
                        init_sampler=None, episode_namespace: str = "", record=None,
                        n_episodes: int | None = None) -> List[Transition]:
    """按固定采集策略收集 transitions（保留 episode 身份与终止标志）。"""
    from ..env.toy_env import InitCondition, collection_policy

    def _default_init():
        return InitCondition(
            initial_gap=float(rng.uniform(12, 22)),
            relative_speed=float(rng.uniform(-3, 0)),
            main_speed=float(rng.uniform(12, 16)),
            seed=int(rng.integers(0, 1_000_000)),
        )

    init_sampler = init_sampler or _default_init
    transitions: List[Transition] = []
    collected = 0
    ep = episode_id_start
    while (ep - episode_id_start < n_episodes) if n_episodes is not None else (collected < steps):
        init = init_sampler()
        obs = env.reset(regime, init)
        ep_id = f"{episode_namespace}/{ep}" if episode_namespace else ep
        if record is not None:
            record("episodes_manifest", {"episode_id": ep_id, "regime": regime, "init": asdict(init)})
        for step_id in range(max_episode_steps):
            a = collection_policy(obs, rng)
            next_obs, done, info = env.step(a)
            terminated = bool(info.get("merged") or info.get("collision") or info.get("tailgate")
                              or info.get("abnormal_removal") or info.get("normal_arrival"))
            truncated = bool(info.get("timeout") or step_id == max_episode_steps - 1) and not terminated
            transitions.append(Transition(ep_id, step_id, obs.copy(), a,
                                          next_obs.copy(), terminated, truncated))
            if record is not None:
                record("transitions", {"episode_id": ep_id, "regime": regime, "step_id": step_id,
                       "obs": obs, "action_requested": a, "next_obs": next_obs,
                       "terminated": terminated, "truncated": truncated, "info": info})
            collected += 1
            obs = next_obs
            if done:
                break
        ep += 1
    return transitions


def group_by_episode(transitions: Sequence[Transition]) -> List[List[Transition]]:
    episodes: List[List[Transition]] = []
    cur: List[Transition] = []
    cur_id = None
    for t in transitions:
        if cur_id is None or t.episode_id == cur_id:
            cur.append(t)
            cur_id = t.episode_id
        else:
            episodes.append(cur)
            cur = [t]
            cur_id = t.episode_id
    if cur:
        episodes.append(cur)
    return episodes


def transitions_to_segments(transitions: Sequence[Transition], rng: np.random.Generator,
                            seq_len: int = 25) -> Tuple[List[Segment], CoverageReport]:
    """Episode 内非重叠切片（使用真实 next_obs，不跨 reset 拼接）。"""
    T = seq_len
    episodes = group_by_episode(transitions)
    segs: List[Segment] = []
    n_usable = 0
    n_excluded = 0
    n_term = sum(1 for t in transitions if t.terminated)
    n_trunc = sum(1 for t in transitions if t.truncated)
    for ep in episodes:
        n = len(ep)
        if n == 0:
            n_excluded += 1
            continue
        n_usable += 1
        # T transitions supply T+1 observations. Keep terminal tails with right padding.
        start = 0
        while start < n:
            window = ep[start:start + T]
            obs = np.empty((T + 1, window[0].obs.shape[0]), dtype=np.float64)
            obs[:] = window[-1].next_obs
            obs[0] = window[0].obs
            for i, tr in enumerate(window):
                obs[i + 1] = tr.next_obs          # 真实 next_obs，绝不跨 episode
            act = np.zeros((T, 1), dtype=np.float32)
            act[:len(window), 0] = [t.action for t in window]
            valid = np.arange(T) < len(window)
            segs.append(Segment(obs=obs, act=act, valid=valid,
                                episode_id=str(ep[0].episode_id), origin_step=start))
            start += T
    rep = CoverageReport(
        n_transitions=len(transitions), n_episodes=len(episodes),
        n_episodes_usable=n_usable, n_episodes_excluded=n_excluded,
        n_windows=len(segs), n_terminated=n_term, n_truncated=n_trunc,
        n_padded_windows=sum(not s.valid.all() for s in segs),
        n_valid_transitions_in_windows=sum(int(s.valid.sum()) for s in segs),
    )
    return segs, rep


def episodes_to_segments(episodes: Sequence[List[Transition]], rng: np.random.Generator,
                         seq_len: int = 25) -> List[Segment]:
    """对一组 episode 做 episode 内切片（不跨 episode）。"""
    segs = []
    for episode in episodes:
        part, _ = transitions_to_segments(episode, rng, seq_len)
        segs.extend(part)
    return segs


def split_episodes(episodes: Sequence[List[Transition]], test_frac: float = 0.0,
                   seed: int = 0) -> Tuple[List[List[Transition]], List[List[Transition]]]:
    """按 episode 划分训练/测试（先划分再切片，避免片段重叠泄漏）。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(episodes))
    n_test = int(round(len(episodes) * test_frac))
    test_idx = set(idx[:n_test].tolist())
    tr, te = [], []
    for i, ep in enumerate(episodes):
        (te if i in test_idx else tr).append(ep)
    return tr, te
