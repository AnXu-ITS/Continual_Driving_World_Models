"""四臂训练 + 数据流收集（§7.6–§7.7）。

- 相同、按时间到达的真实仿真交互流训练四臂（采集策略独立于学习型 WM）。
- 四臂相同模型/初始化/更新数/minibatch/当前-回放比例/字节预算/规划预算。
- 共同预训练 M0 一次，复制权重与优化器状态后分叉（不靠相同 seed 代替 checkpoint）。
- 数据切片为 episode 感知（见 .data），回放缓冲按字节预算维护并输出审计账本。
"""
from __future__ import annotations

from copy import deepcopy
from typing import List, Optional, Sequence

import numpy as np
import torch
import time
from ..resources import process_memory, tensor_bytes, object_bytes

from ..config import Config
from ..env.toy_env import RampMergeEnv, collection_policy, ACT_DIM
from ..model.buffer import Segment, make_buffer, to_masked_batch, BufferAudit
from ..model.world_model import WorldModel, conditional_nll
from .data import collect_transitions, transitions_to_segments, CoverageReport

ARMS = ("frozen", "sequential", "fifo", "reservoir")


def collect_phase(env: RampMergeEnv, regime: str, steps: int,
                  rng: np.random.Generator, max_episode_steps: int = 150,
                  seq_len: int = 25, record=None, episode_namespace: str = "") -> List[Segment]:
    """按固定采集策略在该 regime 上收集，切成 episode 内非重叠 segment（真实 next_obs）。"""
    transitions = collect_transitions(env, regime, steps, rng, max_episode_steps,
                                      record=record, episode_namespace=episode_namespace)
    segs, coverage = transitions_to_segments(transitions, rng, seq_len)
    if record is not None:
        from dataclasses import asdict
        record("coverage", {"regime": regime, "namespace": episode_namespace, **asdict(coverage)})
    return segs


def collect_phase_with_coverage(env: RampMergeEnv, regime: str, steps: int,
                                rng: np.random.Generator, max_episode_steps: int = 150
                                ) -> tuple[List[Segment], CoverageReport]:
    transitions = collect_transitions(env, regime, steps, rng, max_episode_steps)
    return transitions_to_segments(transitions, rng)


def _make_model(cfg: Config, obs_dim: int) -> WorldModel:
    return WorldModel(obs_dim, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)


def _train_phase(model: WorldModel, optimizer: torch.optim.Optimizer,
                 current: List[Segment], buffer, cfg: Config, rng: np.random.Generator, step_callback=None) -> dict:
    """一个阶段的固定配额更新。current=当前阶段数据；buffer=回放（可为 none）。

    公平性（§7.6「相同 minibatch」）：回放臂的总 minibatch 与 frozen/sequential 一致，
    按 current:replay 比例拆分（而非 current 全量 + replay 全量 = 2× 批）。
    历史一致性：burn-in = history_steps（与部署/规划/排序共用相同历史长度）。
    """
    model.train()
    replay = buffer is not None and len(buffer) > 0
    if replay:
        ratio = cfg.training.current_replay_ratio
        n_rep = int(round(cfg.training.batch_size * ratio / (1.0 + ratio)))
        n_cur = cfg.training.batch_size - n_rep
    else:
        n_cur, n_rep = cfg.training.batch_size, 0
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)
    started=time.perf_counter()
    counts={'actual_updates':0,'current_segment_draws':0,'replay_segment_draws':0,'valid_training_targets':0}
    for update in range(1, cfg.training.updates_per_phase+1):
        cur_batch = None
        if current and n_cur > 0:
            idx = rng.integers(0, len(current), size=n_cur)
            cur_batch = to_masked_batch([current[i] for i in idx])
        rep_batch = None
        if replay and n_rep > 0:
            segs = buffer.sample(n_rep, rng)
            rep_batch = to_masked_batch(segs)

        loss = torch.zeros(())
        n_terms = 0
        for obs_np, act_np, mask in (b for b in (cur_batch, rep_batch) if b is not None):
            lengths=mask.sum(axis=1)
            counts['valid_training_targets']+=int((lengths-np.minimum(burn_in,lengths-1)).sum())
            obs = torch.as_tensor(obs_np, dtype=torch.float32)
            act = torch.as_tensor(act_np, dtype=torch.float32)
            loss = loss + len(obs_np) * conditional_nll(model, obs, act, burn_in=burn_in, valid_mask=mask)
            n_terms += len(obs_np)
        if n_terms == 0:
            continue
        loss = loss / n_terms
        if not torch.isfinite(loss):
            raise FloatingPointError('Algorithmic nonfinite training loss; retain failed unit, no silent exclusion')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        counts['actual_updates']+=1
        counts['current_segment_draws']+=0 if cur_batch is None else len(cur_batch[0])
        counts['replay_segment_draws']+=0 if rep_batch is None else len(rep_batch[0])
        if step_callback is not None and (update % cfg.training.recovery_interval == 0 or update == cfg.training.updates_per_phase):
            step_callback(update)
    return {**counts,'update_wall_seconds':time.perf_counter()-started,
            'current_phase_array_payload_bytes':sum(s.nbytes() for s in current),
            'model_tensor_bytes':tensor_bytes(model.state_dict()),'optimizer_tensor_bytes':tensor_bytes(optimizer.state_dict()),
            'buffer_array_payload_bytes':buffer._payload_bytes() if buffer else 0,
            'buffer_python_object_estimate_bytes':object_bytes(buffer) if buffer else 0,
            'buffer_audit_seen_keys_estimate_bytes':object_bytes(buffer._seen_keys) if buffer else 0,
            **process_memory()}


def pretrain_m0(model: WorldModel, phase0: List[Segment], cfg: Config, seed: int) -> dict:
    """共同预训练：只学首个情境，返回 {model, optimizer} 的 state_dict（供四臂分叉复制）。"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    costs = _train_phase(model, optimizer, phase0, None, cfg, rng)
    return {"model": deepcopy(model.state_dict()),
            "optimizer": deepcopy(optimizer.state_dict()), "costs":costs}


def train_arm(arm: str, model: WorldModel, stream: List[List[Segment]],
              cfg: Config, seed: int, pretrained: Optional[dict] = None,
              phase_labels: Optional[Sequence[str]] = None, checkpoint_callback=None,
              recovery_callback=None, resource_callback=None
              ) -> tuple[List[dict], List[Optional[BufferAudit]]]:
    """按 arm 规则在 stream（list[phase]->segments）上训练。

    pretrained: 若提供，则所有臂从同一 M0 权重/优化器分叉（phase 0 不再各自训练）。
    返回 (checkpoints, buffer_audits)；checkpoints[0] 即 M0。
    """
    assert arm in ARMS
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    if pretrained is not None:
        model.load_state_dict(pretrained["model"])
        optimizer.load_state_dict(pretrained["optimizer"])

    buffer = None
    if arm == "fifo":
        buffer = make_buffer("fifo", cfg.buffers.capacity_bytes)
    elif arm == "reservoir":
        buffer = make_buffer("reservoir", cfg.buffers.capacity_bytes, seed=seed)

    labels = list(phase_labels) if phase_labels is not None else [str(i) for i in range(len(stream))]

    checkpoints: List[dict] = []
    buffer_audits: List[Optional[BufferAudit]] = []
    for phase_idx, phase_segments in enumerate(stream):
        def snapshot():
            return {"model":deepcopy(model.state_dict()),"optimizer":deepcopy(optimizer.state_dict()),
                    "rng_state":deepcopy(rng.bit_generator.state),"torch_rng_state":torch.get_rng_state().clone(),
                    "buffer":deepcopy(buffer),"buffer_audit":buffer.audit().to_dict() if buffer else None,
                    "phase_idx":phase_idx}
        def on_update(update):
            if phase_idx == 2 and recovery_callback is not None:
                recovery_callback(update, snapshot())
        label = labels[phase_idx]
        costs=None
        if arm in ("fifo", "reservoir") and buffer is not None:
            for s in phase_segments:
                buffer.add(s, phase=label)
        if arm == "frozen":
            if phase_idx == 0 and pretrained is None:
                costs=_train_phase(model, optimizer, phase_segments, None, cfg, rng)
            # phase_idx>0 不再训练
        elif arm == "sequential":
            if phase_idx == 0 and pretrained is None:
                costs=_train_phase(model, optimizer, phase_segments, None, cfg, rng)
            elif phase_idx > 0:
                costs=_train_phase(model, optimizer, phase_segments, None, cfg, rng, on_update)
        else:  # fifo / reservoir
            if phase_idx == 0 and pretrained is None:
                costs=_train_phase(model, optimizer, phase_segments, None, cfg, rng)
            elif phase_idx > 0:
                costs=_train_phase(model, optimizer, phase_segments, buffer, cfg, rng, on_update)
        if resource_callback is not None:
            resource_callback(phase_idx, costs or {'actual_updates':0,**process_memory()})
        checkpoints.append(deepcopy(model.state_dict()))
        buffer_audits.append(buffer.audit() if buffer is not None else None)
        if checkpoint_callback is not None:
            checkpoint_callback(phase_idx, snapshot())
    return checkpoints, buffer_audits
