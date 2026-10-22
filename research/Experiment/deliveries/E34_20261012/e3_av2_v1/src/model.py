"""Map-conditioned multi-agent prediction backbone (protocol section 5.3).

Fixed architecture, identical for all four methods:

======================  ====================================================
actor encoder           shared MLP + 2-layer GRU, hidden = 128
map encoder             point MLP + masked pooling, width = 128
interaction             2 layers of actor-actor / actor-map attention, 4 heads
decoder                 actor-level GRU, hidden = 128, velocity increments
output                  one deterministic 60-step trajectory per actor
======================  ====================================================

Time authority
--------------
:meth:`E3PredictionModel.forward` accepts only the history window.  Passing a
tensor with more than ``history_steps`` timesteps is an error, so the future can
not reach the network even by accident.  During the rollout every actor -
including neighbours - is advanced with the model's own prediction; ground-truth
future neighbour states are never injected.

Padding
-------
Actor histories are compacted to their valid subsequence and run through
``pack_padded_sequence``, so neither slot padding nor invalid timesteps can
change the encoded state.  Map points are masked before pooling, so perturbing
masked-out points cannot change a polyline token.

Velocity integration convention
-------------------------------
``v[t+1] = v[t] + dv[t]`` and ``p[t+1] = p[t] + v[t+1] * dt`` (semi-implicit
Euler).  Training and evaluation use the same convention
(:attr:`ModelConfig.position_increment_uses_v_next`), and the loss reports the
position and velocity terms separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    FUTURE_STEPS,
    HISTORY_STEPS,
    MAP_ATTR_DIM,
    MAP_POINT_DIM,
    N_OBJECT_TYPES,
    ORIGIN_INDEX,
    STATE_DIM,
    ModelConfig,
)

__all__ = [
    "E3PredictionModel",
    "ModelOutput",
    "build_model",
    "count_parameters",
    "to_torch_batch",
    "model_inputs",
    "MODEL_INPUT_KEYS",
    "LABEL_KEYS",
    "normalize_positions",
    "normalize_velocities",
]


class ModelOutput(dict):
    """Dictionary with attribute access for the two rollout tensors."""

    @property
    def positions(self) -> torch.Tensor:
        return self["positions"]

    @property
    def velocities(self) -> torch.Tensor:
        return self["velocities"]


def _mlp(dims, activation=nn.ReLU, final_activation=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class ActorEncoder(nn.Module):
    """Shared MLP + 2-layer GRU over the *valid* history of each actor."""

    def __init__(self, cfg: ModelConfig, state_dim: int = STATE_DIM) -> None:
        super().__init__()
        hidden = cfg.history_hidden
        self.hidden = hidden
        self.state_dim = state_dim
        self.input_proj = _mlp([state_dim, hidden, hidden])
        self.type_embed = nn.Embedding(N_OBJECT_TYPES, hidden)
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=2,
            batch_first=True,
            dropout=cfg.dropout if cfg.dropout > 0 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        states: torch.Tensor,  # [B, N, T, S]
        valid: torch.Tensor,  # [B, N, T] bool
        types: torch.Tensor,  # [B, N] int64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, t, s = states.shape
        lengths = valid.sum(dim=2)  # [B, N]
        flat_states = states.reshape(b * n, t, s)
        flat_valid = valid.reshape(b * n, t)
        features = self.input_proj(flat_states)

        # Compact each actor's valid subsequence; invalid steps are never fed to
        # the recurrent unit, so padding cannot change the hidden state.
        order = torch.argsort(~flat_valid, dim=1, stable=True)  # valid first
        gathered = torch.gather(
            features, 1, order.unsqueeze(-1).expand(-1, -1, features.shape[-1])
        )

        safe_lengths = lengths.reshape(-1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            gathered, safe_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=int(safe_lengths.max().item())
        )
        last_index = (safe_lengths - 1).clamp(min=0)
        token = outputs[torch.arange(outputs.shape[0]), last_index]
        token = token * (lengths.reshape(-1) > 0).to(token.dtype).unsqueeze(-1)

        token = token.reshape(b, n, self.hidden)
        token = token + self.type_embed(types.clamp(0, N_OBJECT_TYPES - 1))
        token = self.norm(token)

        # Last valid history state per actor, used to seed the rollout.
        last_pos = states[:, :, ORIGIN_INDEX, :2]
        last_vel = states[:, :, ORIGIN_INDEX, 2:4]
        present_at_origin = valid[:, :, ORIGIN_INDEX].unsqueeze(-1)
        last_state = torch.cat([last_pos, last_vel], dim=-1) * present_at_origin.to(
            last_pos.dtype
        )
        actor_mask = (lengths > 0).unsqueeze(-1)
        return token * actor_mask.to(token.dtype), last_state


class MapEncoder(nn.Module):
    """Point MLP + masked pooling to a width-128 token per polyline."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        width = cfg.map_pool_width
        self.point_mlp = _mlp([MAP_POINT_DIM, width, width])
        self.attr_embed = nn.ModuleList(
            [nn.Embedding(8, width) for _ in range(MAP_ATTR_DIM)]
        )
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(
        self,
        points: torch.Tensor,  # [B, P, K, 4]
        point_valid: torch.Tensor,  # [B, P, K] bool
        attrs: torch.Tensor,  # [B, P, 3] int64
        polyline_valid: torch.Tensor,  # [B, P] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.point_mlp(points)
        neg = torch.finfo(feat.dtype).min / 4
        masked = feat.masked_fill(~point_valid.unsqueeze(-1), neg)
        pooled = masked.max(dim=2).values  # [B, P, W]
        pooled = torch.where(polyline_valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        attr = torch.zeros_like(pooled)
        for i, embed in enumerate(self.attr_embed):
            attr = attr + embed(attrs[:, :, i].clamp(0, 7))
        token = self.norm(pooled + attr)
        token = token * polyline_valid.unsqueeze(-1).to(token.dtype)
        token = torch.nan_to_num(token, nan=0.0, posinf=0.0, neginf=0.0)
        return token, polyline_valid


class AttentionBlock(nn.Module):
    """Actor self-attention followed by actor-to-map cross-attention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.history_hidden
        self.hidden = hidden
        self.heads = cfg.attention_heads
        self.self_attn = nn.MultiheadAttention(
            hidden, cfg.attention_heads, dropout=cfg.dropout, batch_first=True
        )
        self.cross_q = nn.Linear(hidden, hidden)
        self.cross_kv = nn.Linear(hidden, 2 * hidden)
        self.cross_out = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.ffn = _mlp([hidden, hidden * cfg.ffn_expansion, hidden])

    def forward(
        self,
        actor: torch.Tensor,  # [B, N, H]
        actor_mask: torch.Tensor,  # [B, N] bool (True = keep)
        map_tokens: torch.Tensor,  # [B, P, H]
        map_mask: torch.Tensor,  # [B, P] bool
    ) -> torch.Tensor:
        residual = actor
        attn_out, _ = self.self_attn(
            actor, actor, actor, key_padding_mask=~actor_mask, need_weights=False
        )
        actor = self.norm1(residual + attn_out)

        residual = actor
        q = self.cross_q(actor)
        kv = self.cross_kv(map_tokens)
        k, v = kv.chunk(2, dim=-1)
        b, n, h = q.shape
        heads = self.heads
        q = q.reshape(b, n, heads, h // heads).transpose(1, 2)
        k = k.reshape(b, -1, heads, h // heads).transpose(1, 2)
        v = v.reshape(b, -1, heads, h // heads).transpose(1, 2)
        attn = torch.softmax(
            (q @ k.transpose(-2, -1)) / math.sqrt(h // heads)
            + _mask_bias(~map_mask)[:, None, None, :],
            dim=-1,
        )
        attn = torch.nan_to_num(attn, nan=0.0)
        cross = (attn @ v).transpose(1, 2).reshape(b, n, h)
        actor = self.norm2(residual + self.cross_out(cross))
        actor = self.norm3(actor + self.ffn(actor))
        return actor * actor_mask.unsqueeze(-1).to(actor.dtype)


def _mask_bias(mask: torch.Tensor) -> torch.Tensor:
    """Additive attention bias: ``mask`` True means 'block this key'."""
    return torch.where(
        mask,
        torch.full_like(mask, float("-inf"), dtype=torch.float32),
        torch.zeros_like(mask, dtype=torch.float32),
    )


class RolloutDecoder(nn.Module):
    """Actor-level GRU producing velocity increments integrated into positions."""

    def __init__(self, cfg: ModelConfig, dt: float = 0.1, state_dim: int = 4) -> None:
        super().__init__()
        hidden = cfg.decoder_hidden
        self.hidden = hidden
        self.dt = float(dt)
        self.use_v_next = bool(cfg.position_increment_uses_v_next)
        self.input_proj = _mlp([hidden + hidden + state_dim, hidden, hidden])
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.delta_head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.delta_head.weight, std=1e-3)

    def forward(
        self,
        actor_tokens: torch.Tensor,  # [B, N, H]
        map_summary: torch.Tensor,  # [B, H]
        initial_state: torch.Tensor,  # [B, N, 4] -> (x, y, vx, vy)
        n_steps: int = FUTURE_STEPS,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, h = actor_tokens.shape
        pos = initial_state[:, :, :2]
        vel = initial_state[:, :, 2:4]
        map_ctx = map_summary.unsqueeze(1).expand(-1, n, -1)
        # Every actor slot (focal and neighbours) is advanced by the same
        # actor-level GRU with the model's own previous prediction, so no
        # ground-truth future neighbour state can enter the rollout.
        flat_tokens = actor_tokens.reshape(b * n, h)
        flat_map = map_ctx.reshape(b * n, h)
        hidden = None
        positions = []
        velocities = []
        for _ in range(int(n_steps)):
            step_state = torch.cat([pos, vel], dim=-1).reshape(b * n, -1)
            inp = self.input_proj(torch.cat([flat_tokens, flat_map, step_state], dim=-1))
            out, hidden = self.gru(inp.unsqueeze(1), hidden)
            delta = self.delta_head(out[:, 0]).reshape(b, n, 2)
            vel = vel + delta
            if self.use_v_next:
                pos = pos + vel * self.dt
            else:
                pos = pos + (vel - delta) * self.dt
            positions.append(pos)
            velocities.append(vel)
        return torch.stack(positions, dim=2), torch.stack(velocities, dim=2)


class E3PredictionModel(nn.Module):
    """Map-conditioned multi-agent prediction component."""

    def __init__(self, cfg: Optional[ModelConfig] = None, sampling_hz: int = 10) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.history_steps = HISTORY_STEPS
        self.future_steps = FUTURE_STEPS
        self.dt = 1.0 / float(sampling_hz)
        self.actor_encoder = ActorEncoder(self.cfg)
        self.map_encoder = MapEncoder(self.cfg)
        self.blocks = nn.ModuleList(
            [AttentionBlock(self.cfg) for _ in range(self.cfg.attention_layers)]
        )
        self.decoder = RolloutDecoder(self.cfg, dt=self.dt)

    # -- forward ----------------------------------------------------------- #
    def forward(
        self,
        actor_states: torch.Tensor,
        actor_valid: torch.Tensor,
        actor_type: torch.Tensor,
        map_points: torch.Tensor,
        map_point_valid: torch.Tensor,
        map_attrs: torch.Tensor,
        map_polyline_valid: torch.Tensor,
    ) -> ModelOutput:
        if actor_states.dim() != 4:
            raise ValueError("actor_states must be [B, N, T, S]")
        if actor_states.shape[2] > self.history_steps:
            raise ValueError(
                "the model only accepts the history window "
                f"(<= {self.history_steps} steps), got {actor_states.shape[2]}: "
                "feeding the future is a time-authority violation"
            )
        if actor_valid.shape[:3] != actor_states.shape[:3]:
            raise ValueError("actor_valid must match actor_states on [B, N, T]")
        if map_points.shape[-1] != MAP_POINT_DIM:
            raise ValueError("map_points must have 4 features (x, y, tx, ty)")

        actor_tokens, last_state = self.actor_encoder(
            actor_states, actor_valid.bool(), actor_type.long()
        )
        actor_mask = actor_valid.any(dim=2)
        actor_mask[:, 0] = True  # the focal slot always participates
        map_tokens, map_mask = self.map_encoder(
            map_points, map_point_valid.bool(), map_attrs.long(), map_polyline_valid.bool()
        )
        # A scenario with no usable map is excluded upstream; if it ever reaches
        # the model, keep one zeroed key unmasked so attention stays finite.
        if not bool(map_mask.any().item()):
            map_mask = map_mask.clone()
            map_mask[:, 0] = True
            map_tokens = map_tokens.clone()
            map_tokens[:, 0] = 0.0
        for block in self.blocks:
            actor_tokens = block(actor_tokens, actor_mask, map_tokens, map_mask)
        weights = map_mask.unsqueeze(-1).to(map_tokens.dtype)
        denom = weights.sum(dim=1).clamp(min=1.0)
        map_summary = (map_tokens * weights).sum(dim=1) / denom
        map_summary = torch.nan_to_num(map_summary, nan=0.0, posinf=0.0, neginf=0.0)

        positions, velocities = self.decoder(
            actor_tokens, map_summary, last_state, n_steps=self.future_steps
        )
        return ModelOutput(
            positions=positions,
            velocities=velocities,
            actor_tokens=actor_tokens,
            map_summary=map_summary,
            actor_mask=actor_mask,
        )

    # -- introspection ----------------------------------------------------- #
    def n_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> Dict[str, Any]:
        return {
            "n_parameters": self.n_parameters(),
            "history_hidden": self.cfg.history_hidden,
            "attention_layers": self.cfg.attention_layers,
            "attention_heads": self.cfg.attention_heads,
            "map_pool_width": self.cfg.map_pool_width,
            "decoder_hidden": self.cfg.decoder_hidden,
            "actor_slots": self.cfg.actor_slots,
            "map_polylines": self.cfg.map_polylines,
            "points_per_polyline": self.cfg.points_per_polyline,
            "output_modes": self.cfg.output_modes,
            "future_teacher_forcing": self.cfg.future_teacher_forcing,
            "position_increment_uses_v_next": self.cfg.position_increment_uses_v_next,
            "focal_hidden_state_hook": "actor_tokens[:, 0]",
        }

    def focal_hidden_state(
        self,
        actor_states: torch.Tensor,
        actor_valid: torch.Tensor,
        actor_type: torch.Tensor,
        map_points: torch.Tensor,
        map_point_valid: torch.Tensor,
        map_attrs: torch.Tensor,
        map_polyline_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Encoded focal state before interaction; used by the time-authority test."""
        actor_tokens, _ = self.actor_encoder(
            actor_states, actor_valid.bool(), actor_type.long()
        )
        return actor_tokens[:, 0]


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_model(cfg: Optional[ModelConfig] = None, sampling_hz: int = 10) -> E3PredictionModel:
    return E3PredictionModel(cfg, sampling_hz=sampling_hz)


# --------------------------------------------------------------------------- #
# Batch adapter and shared normalisation
# --------------------------------------------------------------------------- #

#: Keys of a collated numpy batch that are model inputs.
MODEL_INPUT_KEYS: Tuple[str, ...] = (
    "actor_states",
    "actor_valid",
    "actor_type",
    "map_points",
    "map_point_valid",
    "map_attrs",
    "map_polyline_valid",
)

#: Keys of a collated numpy batch that are supervision only.
LABEL_KEYS: Tuple[str, ...] = (
    "future_pos",
    "future_vel",
    "future_valid",
    "aux_target",
)

_INT_KEYS = ("actor_type", "map_attrs")


def to_torch_batch(batch: Mapping[str, Any], device: str = "cpu") -> Dict[str, Any]:
    """Convert a collated numpy batch into model-ready torch tensors.

    Only the keys in :data:`MODEL_INPUT_KEYS` are passed to the network; labels
    are returned under the same dict for the loss and the evaluator but are never
    forwarded to the encoder.
    """
    out: Dict[str, Any] = {}
    for key in MODEL_INPUT_KEYS:
        if key not in batch:
            continue
        arr = np.asarray(batch[key])
        if key in _INT_KEYS:
            tensor = torch.as_tensor(arr.astype(np.int64))
        elif arr.dtype == np.bool_:
            tensor = torch.as_tensor(arr.astype(bool))
        else:
            tensor = torch.as_tensor(arr.astype(np.float32))
        out[key] = tensor.to(device)
    for key in LABEL_KEYS:
        if key not in batch:
            continue
        arr = np.asarray(batch[key])
        if arr.dtype == np.bool_:
            tensor = torch.as_tensor(arr.astype(bool))
        else:
            tensor = torch.as_tensor(arr.astype(np.float32))
        out[key] = tensor.to(device)
    if "meta" in batch:
        out["meta"] = list(batch["meta"])
    if "scenario_ids" in batch:
        out["scenario_ids"] = list(batch["scenario_ids"])
    return out


def model_inputs(batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Strict subset of a batch that may be handed to :meth:`forward`."""
    return {key: batch[key] for key in MODEL_INPUT_KEYS if key in batch}


def normalize_positions(positions: torch.Tensor, position_scale_m: float) -> torch.Tensor:
    return positions / float(position_scale_m)


def normalize_velocities(velocities: torch.Tensor, velocity_scale_mps: float) -> torch.Tensor:
    return velocities / float(velocity_scale_mps)
