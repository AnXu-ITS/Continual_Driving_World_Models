"""四臂训练 + 数据流收集（§7.6–§7.7）。

- 相同、按时间到达的真实仿真交互流训练四臂（采集策略独立于学习型 WM）。
- 四臂相同模型/初始化/更新数/minibatch/当前-回放比例/字节预算/规划预算。
- 每个顺序的初始模型在首个情境共同预训练；顺序内所有方法从同一训练种子 checkpoint 分叉。
"""
from __future__ import annotations

from copy import deepcopy
from typing import List, Optional

import numpy as np
import torch

from ..config import Config
from ..env.toy_env import RampMergeEnv, collection_policy, ACT_DIM
from ..model.buffer import Segment, make_buffer, to_batch
from ..model.world_model import WorldModel, nll_loss

ARMS = ("frozen", "sequential", "fifo", "reservoir")


def collect_phase(env: RampMergeEnv, regime: str, steps: int,
                  rng: np.random.Generator, max_episode_steps: int = 150) -> List[Segment]:
    """按固定采集策略在该 regime 上收集 transitions（采样多样化初始条件），切成固定长度 segment。"""
    from ..env.toy_env import InitCondition
    transitions: List[tuple[np.ndarray, float, np.ndarray]] = []
    collected = 0
    while collected < steps:
        init = InitCondition(
            initial_gap=float(rng.uniform(12, 22)),
            relative_speed=float(rng.uniform(-3, 0)),
            main_speed=float(rng.uniform(12, 16)),
            seed=int(rng.integers(0, 1_000_000)),
        )
        obs = env.reset(regime, init)
        for _ in range(max_episode_steps):
            a = collection_policy(obs, rng)
            next_obs, done, _ = env.step(a)
            transitions.append((obs.copy(), a, next_obs.copy()))
            collected += 1
            obs = next_obs
            if done:
                break
    return transitions_to_segments(transitions, rng)


def transitions_to_segments(transitions, rng: np.random.Generator,
                            seq_len: int = 25) -> List[Segment]:
    """把 (obs, act, next_obs) 列表切成 seq_len 长度的 (obs (T+1), act (T)) 片段。"""
    segs: List[Segment] = []
    T = seq_len
    n = len(transitions)
    if n < T + 1:
        return segs
    # 随机起点滑动切段（重叠计入存储——见 §7.6 公平性）
    for _ in range(max(1, n // (T + 1))):
        start = int(rng.integers(0, n - T))
        chunk = transitions[start:start + T + 1]
        obs = np.stack([c[0] for c in chunk], axis=0)          # (T+1, obs_dim)
        act = np.array([[c[1]] for c in chunk[:-1]], dtype=np.float32)  # (T, 1)
        segs.append(Segment(obs=obs, act=act))
    return segs


def _make_model(cfg: Config, obs_dim: int) -> WorldModel:
    return WorldModel(obs_dim, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)


def _train_phase(model: WorldModel, optimizer: torch.optim.Optimizer,
                 current: List[Segment], buffer, cfg: Config, rng: np.random.Generator) -> None:
    """一个阶段的固定配额更新。current=当前阶段数据；buffer=回放（可为 none）。

    公平性（§7.6「相同 minibatch」）：回放臂的总 minibatch 与 frozen/sequential 一致，
    按 current:replay 比例拆分（而非 current 全量 + replay 全量 = 2× 批）。
    """
    model.train()
    replay = buffer is not None and len(buffer) > 0
    if replay:
        ratio = cfg.training.current_replay_ratio
        n_rep = int(round(cfg.training.batch_size * ratio / (1.0 + ratio)))
        n_cur = cfg.training.batch_size - n_rep
    else:
        n_cur, n_rep = cfg.training.batch_size, 0
    for _ in range(cfg.training.updates_per_phase):
        # 当前批
        if current and n_cur > 0:
            idx = rng.integers(0, len(current), size=n_cur)
            cur_batch = to_batch([current[i] for i in idx])
        else:
            cur_batch = None
        # 回放批（同总 minibatch，比例 current:replay）
        rep_batch = None
        if replay and n_rep > 0:
            segs = buffer.sample(n_rep, rng)
            rep_batch = to_batch(segs)

        def _loss(obs_np, act_np):
            obs = torch.as_tensor(obs_np, dtype=torch.float32)
            act = torch.as_tensor(act_np, dtype=torch.float32)
            return nll_loss(model, obs, act)

        loss = torch.zeros(())
        n_terms = 0
        if cur_batch is not None:
            loss = loss + _loss(*cur_batch)
            n_terms += 1
        if rep_batch is not None:
            loss = loss + cfg.training.current_replay_ratio * _loss(*rep_batch)
            n_terms += 1
        if n_terms == 0:
            continue
        loss = loss / n_terms
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_arm(arm: str, model: WorldModel, stream: List[List[Segment]],
              cfg: Config, seed: int) -> List[dict]:
    """按 arm 规则在 stream（list[phase]->segments）上训练，返回每个阶段末的 checkpoint。"""
    assert arm in ARMS
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    buffer = None
    if arm == "fifo":
        buffer = make_buffer("fifo", cfg.buffers.fifo_capacity)
    elif arm == "reservoir":
        buffer = make_buffer("reservoir", cfg.buffers.reservoir_capacity, seed=seed)

    checkpoints: List[dict] = []
    for phase_idx, phase_segments in enumerate(stream):
        if arm == "frozen":
            # 只学首个情境，之后冻结全部预测权重
            if phase_idx == 0:
                _train_phase(model, optimizer, phase_segments, None, cfg, rng)
            # phase_idx>0 不再训练
        elif arm == "sequential":
            _train_phase(model, optimizer, phase_segments, None, cfg, rng)
        else:  # fifo / reservoir
            if buffer is not None:
                for s in phase_segments:
                    buffer.add(s)
            _train_phase(model, optimizer, phase_segments, buffer, cfg, rng)
        checkpoints.append(deepcopy(model.state_dict()))
    return checkpoints
