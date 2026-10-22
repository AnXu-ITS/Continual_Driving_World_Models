"""测试公共工具：小模型、真实片段采集、录制型环境包装。"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.replay import Segment, segments_to_batch
from src.rssm import ModelConfig, build_model
from src.stream import CausalStream, sequence_for
from src.sumo_env import BaseRegimeEnv, InitCondition, make_env


def small_model(seed: int = 0):
    return build_model(ModelConfig.small(), None, seed=seed)


def small_cfg() -> ModelConfig:
    return ModelConfig.small()


class RecordingEnv(BaseRegimeEnv):
    """包装任意后端，逐 episode 记录状态序列（用于验证"没有跨 reset 伪造转移"）。"""

    def __init__(self, inner: BaseRegimeEnv):
        self.inner = inner
        self.backend = f"recording:{inner.backend}"
        self.episodes: List[List[np.ndarray]] = []
        self.regimes: List[str] = []
        self._cur: Optional[List[np.ndarray]] = None

    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        obs = self.inner.reset(regime, init)
        self.last_init = init
        self._cur = [np.asarray(obs, dtype=np.float64).copy()]
        self.episodes.append(self._cur)
        self.regimes.append(regime)
        return obs

    def step(self, action: float):
        obs, done, info = self.inner.step(action)
        self._cur.append(np.asarray(obs, dtype=np.float64).copy())
        return obs, done, info

    def close(self) -> None:
        self.inner.close()


def collect_segments(order: str = "O1", blocks: int = 1, transitions_per_block: int = 400,
                     trigger: int = 200, seed: int = 0, recording: bool = False,
                     backend: str = "toy"):
    """用真实 CausalStream 采集片段；返回 (segments, stream, env)。"""
    schedule = sequence_for(order)[:blocks]
    env = make_env(backend, regime=schedule[0])
    if recording:
        env = RecordingEnv(env)
    stream = CausalStream(env, schedule, transitions_per_block=transitions_per_block,
                          updates_trigger_every=trigger, seed=seed)
    segs: List[Segment] = []
    for it in stream:
        if it.packet is not None:
            segs.extend(it.packet.segments)
            it.packet.expire()
    return segs, stream, env


def batch_from(segs: Sequence[Segment], device: str = "cpu") -> Dict[str, torch.Tensor]:
    npb = segments_to_batch(segs)
    return {k: torch.as_tensor(v, device=device) for k, v in npb.items()}


def packet_from(segs: Sequence[Segment], index: int = 0):
    from src.stream import Packet
    return Packet(packet_index=index, first_arrival_index=0,
                  last_arrival_index=max(0, len(segs)), n_arrivals=len(segs),
                  segments=list(segs), block_indices=[0])


def copy_model(model):
    return copy.deepcopy(model)
