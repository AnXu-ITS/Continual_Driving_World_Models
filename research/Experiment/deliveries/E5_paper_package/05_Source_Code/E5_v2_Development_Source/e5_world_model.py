# =============================================================================
# E5-B / E5-C : the compact driving world model
#
# Implements design document sections 6.3, 6.4 and 7.
#
#   z_t   = E_phi0(o_t)                          encoder, FROZEN      (6.3)
#   z_hat = F_theta(z_{t-H:t}, a_{t-H:t})        predictor, ADAPTABLE (6.3)
#   L_adapt = mean || F_theta(...) - sg(E(o_{i+1})) ||^2              (6.3)
#
# and the three main methods of section 7, which differ ONLY in what happens to
# theta between episodes:
#
#   F Frozen      theta_e = theta_0                       never updated
#   E Episodic    theta_0 -> theta'_e -> theta_0          reset each episode
#   P Persistent  theta_e -> theta'_e -> theta_{e+1}      weights carried over
#
# with the section 7 requirement that E and P share identical recent-window and
# optimizer lifecycles, so the only difference is parameter persistence.
#
# The encoder is deliberately tiny and deterministic: section 3.3 requires the
# representation coordinates not to drift, so that persistent adaptation can be
# isolated from encoder movement.
# =============================================================================

"""Compact action-conditioned JEPA world model for the E5 driving domain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5_sumo_env import BEV_CHANNELS, BEV_SIZE

# ---------------------------------------------------------------------------
# hyperparameters - frozen here and shared by every method and block
# ---------------------------------------------------------------------------
LATENT_DIM = 64          # per-token latent width
N_TOKENS = 16            # tokens the frozen encoder emits per frame (4x4 grid)
HISTORY = 3              # H in z_{t-H:t}  (design section 6.3)
ACTION_DIM_EMB = 16      # embedding width for the scalar acceleration command
PRED_DEPTH = 4
PRED_HEADS = 4

# section 7: which predictor parameters adaptation may touch.
# `last_layer_only=True` in AdaJEPA selects predictor.transformer.layers[-1] and
# predictor.transformer.norm. Only the predictor is ever adapted.
ADAPT_LAST_LAYER_ONLY = True


# ---------------------------------------------------------------------------
# section 6.3: frozen encoder
# ---------------------------------------------------------------------------
class FrozenEncoder(nn.Module):
    """o_t (C x 128 x 128) -> z_t (N_TOKENS x LATENT_DIM).

    Frozen by construction: every parameter has requires_grad=False and the
    module is put in eval() mode, so section 3.3's "representation coordinates do
    not drift" holds literally rather than by convention.
    """

    def __init__(self, in_ch: int = BEV_CHANNELS, latent: int = LATENT_DIM,
                 n_tokens: int = N_TOKENS):
        super().__init__()
        self.in_ch = in_ch
        self.latent = latent
        self.n_tokens = n_tokens
        self.grid = int(round(math.sqrt(n_tokens)))
        assert self.grid * self.grid == n_tokens, "n_tokens must be a perfect square"

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(self.grid)
        self.proj = nn.Conv2d(64, latent, 1)
        self._freeze()

    def _freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):        # never leave eval
        return super().train(False)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, C, H, W) or (B, T, C, H, W) -> (B, n_tokens, latent)."""
        flat = obs
        lead_shape = None
        if obs.dim() == 5:
            B, T = obs.shape[0], obs.shape[1]
            flat = obs.reshape(B * T, *obs.shape[2:])
            lead_shape = (B, T)
        h = self.stem(flat)
        h = self.pool(h)
        h = self.proj(h)                       # (N, latent, g, g)
        N = h.shape[0]
        z = h.flatten(2).transpose(1, 2)       # (N, n_tokens, latent)
        if lead_shape is not None:
            z = z.reshape(lead_shape[0], lead_shape[1], z.shape[1], z.shape[2])
        return z


# ---------------------------------------------------------------------------
# section 6.3: action-conditioned predictor
# ---------------------------------------------------------------------------
class ActionEmbedding(nn.Module):
    """Scalar acceleration -> ACTION_DIM_EMB vector (section 6.3: the action must
    correspond to a real executable control)."""

    def __init__(self, emb: int = ACTION_DIM_EMB):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, emb))

    def forward(self, a: torch.Tensor) -> torch.Tensor:   # (...,) -> (..., emb)
        return self.net(a.unsqueeze(-1))


class PredictorBlock(nn.Module):
    """Transformer block with the attribute layout AdaJEPA's selection expects.

    `last_layer_only` in planning/adajepa.py selects
    `predictor.transformer.layers[-1].parameters()` and
    `predictor.transformer.norm.parameters()`, so the structure below mirrors
    that: a `.transformer` with a ModuleList `.layers` and a final `.norm`.
    Keeping the same shape means the E5 predictor-only definition transfers
    unchanged from E5-A to E5-B.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 2, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.SiLU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class PredictorTransformer(nn.Module):
    """Holds `.layers` and `.norm` exactly as AdaJEPA's parameter selection reads."""

    def __init__(self, dim: int, depth: int, heads: int):
        super().__init__()
        self.layers = nn.ModuleList([PredictorBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attn_mask)
        return self.norm(x)


class DrivingPredictor(nn.Module):
    """z_hat_{t+1} = F_theta(z_{t-H:t}, a_{t-H:t}).

    Tokens are laid out as (frame, patch). Each token carries its latent plus the
    action embedding for its own frame, so the predictor is genuinely
    action-conditioned: the same latent history with different actions must give
    different predictions. `verify_action_conditioning` checks that rather than
    assuming it.
    """

    def __init__(self, latent: int = LATENT_DIM, n_tokens: int = N_TOKENS,
                 history: int = HISTORY, action_emb: int = ACTION_DIM_EMB,
                 depth: int = PRED_DEPTH, heads: int = PRED_HEADS):
        super().__init__()
        self.latent = latent
        self.n_tokens = n_tokens
        self.history = history
        dim = latent + action_emb
        self.dim = dim
        self.action_embedding = ActionEmbedding(action_emb)
        self.in_proj = nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, history * n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.transformer = PredictorTransformer(dim, depth, heads)
        self.out_proj = nn.Linear(dim, latent)

    def forward(self, z_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """z_hist: (B, H, n_tokens, latent); a_hist: (B, H) -> (B, n_tokens, latent)."""
        B, H, P, L = z_hist.shape
        act = self.action_embedding(a_hist)                        # (B, H, action_emb)
        act = act.unsqueeze(2).expand(B, H, P, act.shape[-1])       # (B, H, P, emb)
        x = torch.cat([z_hist, act], dim=-1)                        # (B, H, P, dim)
        x = x.reshape(B, H * P, self.dim)
        x = self.in_proj(x) + self.pos
        x = self.transformer(x)
        x = x[:, -P:, :]                                            # last frame's tokens
        return self.out_proj(x)


# ---------------------------------------------------------------------------
# section 6.4: fixed geometric readout
# ---------------------------------------------------------------------------
class GeometricReadout(nn.Module):
    """latent future -> a small fixed set of planner-relevant geometry.

    Section 6.4: trained ONCE during offline base training, then frozen. It is
    never retrained, never adjusted with test labels, and never updated together
    with the predictor. That is an interface-hold test, so it is enforced in code
    (`freeze()`) rather than left to discipline.
    """

    # The v1 target schema, retained verbatim so v1 checkpoints keep loading unchanged.
    # Columns 0-3 are the section 6.4 longitudinal targets; columns 4-5 are the
    # adjacent-lane pair. The 6-column vector accumulated during v1 defect repair, which
    # is why v2 defines its own 4-D NAMED schema in `v2/e5_geometry_v2.py` instead of
    # indexing this one.
    TARGETS = ("gap", "rel_speed", "ego_speed", "ego_accel",
               "lat_gap", "lat_speed")

    def __init__(self, latent: int = LATENT_DIM, n_tokens: int = N_TOKENS,
                 targets=None):
        """targets: optional sequence of target NAMES.

        Defaults to the v1 tuple above so existing checkpoints and code paths are
        untouched. v2 passes its own named schema, which both fixes the output width and
        makes the meaning of each column explicit rather than index-based - the absence of
        such a definition is what allowed a diagnostic to compare a column against the
        wrong reference during v1 repair.
        """
        super().__init__()
        self.targets = tuple(targets) if targets is not None else tuple(self.TARGETS)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(latent * n_tokens, 128), nn.SiLU(),
            nn.Linear(128, len(self.targets)),
        )

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ---------------------------------------------------------------------------
# section 6.4: fixed planner
# ---------------------------------------------------------------------------
@dataclass
class PlannerConfig:
    n_candidates: int = 32          # sampled action sequences
    horizon: int = 8                # decision steps rolled out
    accel_low: float = -4.5
    accel_high: float = 2.6
    target_speed: float = 28.0       # m/s, comparable to the SUMO speed limit band
    w_accel: float = 0.6             # comfort
    w_speed: float = 0.25            # speed tracking
    w_jerk: float = 0.15             # smoothness
    seed: int = 0


class FixedPlanner:
    """Sampling planner over the PREDICTOR's latent rollouts.

    Deliberately simple and never trained: section 6.4 requires the planner to be
    fixed so that any change in behaviour is attributable to the predictor, not
    to a learned policy. The cost is computed on the READOUT geometry, exactly as
    section 10.3's decision-utility chain requires (latent -> readout -> cost ->
    selected trajectory -> first executable command).
    """

    def __init__(self, predictor: DrivingPredictor, readout: GeometricReadout,
                 cfg: Optional[PlannerConfig] = None):
        self.predictor = predictor
        self.readout = readout
        self.cfg = cfg or PlannerConfig()
        self._rs = np.random.RandomState(self.cfg.seed)
        # fixed candidate set per decision, regenerated from a fixed RNG so the
        # planner is deterministic and comparable across methods
        self._candidates = self._make_candidates()
        self.last_debug: Dict[str, object] = {}

    def _make_candidates(self) -> torch.Tensor:
        c = self.cfg
        rs = np.random.RandomState(c.seed)
        seqs = rs.uniform(c.accel_low, c.accel_high, size=(c.n_candidates, c.horizon))
        # include a few interpretable extremes so the candidate set always spans
        # braking hard and accelerating hard
        seqs[0, :] = c.accel_low
        seqs[1, :] = 0.0
        seqs[2, :] = c.accel_high
        return torch.tensor(seqs, dtype=torch.float32)

    @torch.no_grad()
    def plan(self, z_hist: torch.Tensor, a_hist: torch.Tensor,
             cur_speed: float) -> Tuple[float, Dict[str, object]]:
        """Return (first acceleration command, debug info).

        z_hist: (1, H, n_tokens, latent); a_hist: (1, H); cur_speed in m/s.
        """
        c = self.cfg
        # The fixed candidate set is built once on CPU; move it to the latent's
        # device here. Without this the cost accumulation mixes cuda and cpu.
        cands = self._candidates.to(z_hist.device)                  # (K, horizon)
        K, T = cands.shape

        z = z_hist.expand(K, -1, -1, -1).contiguous()               # (K, H, P, L)
        a = a_hist.expand(K, -1).contiguous()                       # (K, H)

        costs = torch.zeros(K, device=z_hist.device)
        speed = torch.full((K,), float(cur_speed), device=z_hist.device)
        prev_a = a[:, -1]
        readout_trace: List[torch.Tensor] = []
        for t in range(T):
            z_next = self.predictor(z, a)                           # (K, P, L)
            geo = self.readout(z_next)                              # (K, 4)
            readout_trace.append(geo)
            accel_cmd = cands[:, t]
            # integrate the readout's own ego dynamics forward so the cost is a
            # function of the predicted geometry, not of a hand-set state machine
            speed = torch.clamp(geo[:, 2], min=0.0)
            gap = geo[:, 0]
            # cost: comfort + speed tracking + smoothness, plus a strong penalty
            # for predicting a gap that has closed (a safety contract, section 6.1)
            cost = (c.w_accel * accel_cmd.pow(2)
                    + c.w_speed * (speed - c.target_speed).pow(2)
                    + c.w_jerk * (accel_cmd - prev_a).pow(2)
                    + 40.0 * F.relu(3.0 - gap))
            costs = costs + cost
            prev_a = accel_cmd
            z = torch.cat([z[:, 1:], z_next.unsqueeze(1)], dim=1)
            a = torch.cat([a[:, 1:], accel_cmd.unsqueeze(1)], dim=1)

        best = int(torch.argmin(costs).item())
        first_cmd = float(cands[best, 0].item())
        # Per-candidate first-step readout values and per-candidate cost.
        #
        # RECORDED BECAUSE A DIAGNOSTIC NEEDED IT. The original debug block exposed only
        # the BEST candidate's first-step readout, which is insufficient to explain a
        # selection: the chosen candidate's prediction and a hypothetical alternative's
        # prediction are not like-for-like, and comparing them produced a contradictory
        # reading during the P-stall investigation (the cost appeared to prefer
        # accelerating while the realized action was hard braking). Exposing the whole
        # candidate set makes the selection checkable directly instead of inferred.
        self.last_debug = {
            "best_index": best,
            "best_cost": float(costs[best].item()),
            "cost_mean": float(costs.mean().item()),
            "cost_std": float(costs.std().item()),
            "candidate_first_actions": [float(cands[i, 0]) for i in range(min(5, K))],
            "readout_first_step_gap": float(readout_trace[0][best, 0].item()),
            "readout_first_step_speed": float(readout_trace[0][best, 2].item()),
            "cand_first_step_speed": [float(readout_trace[0][i, 2].item())
                                      for i in range(K)],
            "cand_first_step_gap": [float(readout_trace[0][i, 0].item())
                                    for i in range(K)],
            "cand_total_cost": [float(costs[i].item()) for i in range(K)],
            "_cands_first": [float(cands[i, 0]) for i in range(K)],
        }
        return first_cmd, self.last_debug


# ---------------------------------------------------------------------------
# the assembled model + the three section-7 methods
# ---------------------------------------------------------------------------
class DrivingWorldModel(nn.Module):
    """Encoder (frozen) + predictor (adaptable) + readout (frozen once trained)."""

    def __init__(self, history: int = HISTORY, readout_targets=None):
        """readout_targets: optional target NAMES for the geometric readout.

        Defaults to None, in which case `GeometricReadout` uses its own v1 TARGETS tuple,
        so every existing construction path is unchanged. v2 supplies its named schema.
        The encoder and predictor are unaffected: both are defined independently of the
        readout's output width, so a v1 predictor can be paired with a v2 readout while
        the readout is retrained.
        """
        super().__init__()
        self.history = history
        self.encoder = FrozenEncoder()
        self.predictor = DrivingPredictor(history=history)
        self.readout = GeometricReadout(targets=readout_targets)

    # -- AdaJEPA-compatible adaptation surface --------------------------------
    @property
    def ada_predictor_params(self) -> List[nn.Parameter]:
        """Exactly what AdaJEPA's `last_layer_only=True` selects:
        predictor.transformer.layers[-1].* plus predictor.transformer.norm.*"""
        if ADAPT_LAST_LAYER_ONLY:
            params = list(self.predictor.transformer.layers[-1].parameters())
            params += list(self.predictor.transformer.norm.parameters())
            return params
        return list(self.predictor.parameters())

    @property
    def ada_encoder_params(self) -> List[nn.Parameter]:
        """Empty: E5 section 3.3's predictor-only variant adapts no encoder."""
        return []

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)


class AdaptTrainer:
    """The transferred AdaJEPA update rule, applied to the driving model.

    Mirrors planning/adajepa.py semantics:
      * one gradient step per call by default (section 6.3 / paper setting)
      * encoder never adapted (section 3.3 predictor-only)
      * loss is the 1-step latent MSE with a stop-gradient target
      * optimizer is constructed INSIDE finetune(), so Adam moments never carry
        across episodes - which is what section 7 requires of BOTH E and P
      * reset() restores a snapshot taken at construction, which is E5-E
    """

    def __init__(self, wm: DrivingWorldModel, lr: float = 5e-4, steps: int = 1,
                 optimizer: str = "adam", last_layer_only: bool = ADAPT_LAST_LAYER_ONLY):
        self.wm = wm
        self.lr = lr
        self.steps = steps
        self.last_layer_only = last_layer_only
        self.optimizer_name = optimizer.lower()
        self.criterion = nn.MSELoss()
        self.device = next(wm.parameters()).device
        self._params = wm.ada_predictor_params
        self._snapshot = [(p, p.detach().clone()) for p in self._params]

    def _make_optimizer(self):
        opts = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
                "sgd": torch.optim.SGD}
        if self.optimizer_name not in opts:
            raise ValueError("unknown optimizer {!r}".format(self.optimizer_name))
        return opts[self.optimizer_name]([{"params": self._params, "lr": self.lr}])

    @torch.no_grad()
    def reset(self) -> None:
        """E5-E: restore the pre-adaptation values exactly."""
        for p, saved in self._snapshot:
            p.copy_(saved)

    def finetune(self, z_hist: torch.Tensor, a_hist: torch.Tensor,
                 z_target: torch.Tensor) -> List[float]:
        """One or more gradient steps on the adaptation loss.

        z_hist: (B, H, P, L), a_hist: (B, H), z_target: (B, P, L) - already
        detached, because the target comes from the frozen encoder's observation
        of what actually happened (section 6.3 stop-gradient).
        """
        if self.steps <= 0:
            return []
        for p in self.wm.predictor.parameters():
            p.requires_grad_(False)
        for p in self._params:
            p.requires_grad_(True)
        self.wm.predictor.train()
        opt = self._make_optimizer()
        losses: List[float] = []
        for _ in range(self.steps):
            opt.zero_grad()
            pred = self.wm.predictor(z_hist, a_hist)
            loss = self.criterion(pred, z_target.detach())
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.wm.predictor.eval()
        for p in self._params:
            p.requires_grad_(False)
        return losses


# ---------------------------------------------------------------------------
# training the base world model (offline, then frozen)
# ---------------------------------------------------------------------------
def make_windows(latents: torch.Tensor, actions: torch.Tensor, history: int):
    """latents (T, P, L), actions (T,) -> (N, H, P, L), (N, H), (N, P, L)."""
    T = latents.shape[0]
    n = T - history
    if n <= 0:
        return None
    zs = torch.stack([latents[i:i + history] for i in range(n)])
    as_ = torch.stack([actions[i:i + history] for i in range(n)])
    tgt = torch.stack([latents[i + history] for i in range(n)])
    return zs, as_, tgt


def train_base(episodes: Sequence[Dict[str, np.ndarray]], wm: DrivingWorldModel,
               epochs: int = 3, batch_size: int = 64, lr: float = 5e-4,
               lr_readout: float = 1e-3,
               seed: int = 0, device: str = "cpu", verbose: bool = True,
               use_mask: bool = False):
    """Train predictor + readout on collected episodes, then FREEZE the readout.

    Section 6.4: the readout is trained exactly once here and is never touched
    again - not during adaptation, not during audit.

    use_mask: when True, an episode's `geometry_mask` (T, n_targets of 1.0/0.0) is used to
    exclude unobserved target entries from the readout loss, so an absent leader does not
    contribute a fabricated gap of 0.0. When False (the default) the original unmasked MSE
    is used, which keeps v1 behaviour identical.
    """
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)

    # ---- cache frozen latents ------------------------------------------------
    Z, A, GEO, GMASK = [], [], [], []
    with torch.no_grad():
        for ep in episodes:
            obs = torch.tensor(ep["bev"], dtype=torch.float32, device=device)
            z = wm.encoder(obs)                       # (T, P, L)
            Z.append(z.cpu())
            A.append(torch.tensor(ep["action"], dtype=torch.float32))
            GEO.append(torch.tensor(ep["geometry"], dtype=torch.float32))
            if use_mask and "geometry_mask" in ep:
                GMASK.append(torch.tensor(ep["geometry_mask"], dtype=torch.float32))
            else:
                # all-ones: every entry observed. Keeps the code path uniform while
                # reproducing v1 exactly when no mask is supplied.
                GMASK.append(torch.ones_like(
                    torch.tensor(ep["geometry"], dtype=torch.float32)))

    zw, aw, tw, gw, gmw = [], [], [], [], []
    for z, a, g, gm in zip(Z, A, GEO, GMASK):
        out = make_windows(z, a, wm.history)
        if out is None:
            continue
        zs, as_, tgt = out
        zw.append(zs); aw.append(as_); tw.append(tgt)
        gw.append(g[wm.history:])
        gmw.append(gm[wm.history:])
    if not zw:
        raise RuntimeError("no training windows were produced")
    ZW = torch.cat(zw); AW = torch.cat(aw); TW = torch.cat(tw); GW = torch.cat(gw)
    GW_mask = torch.cat(gmw) if use_mask else None
    N = ZW.shape[0]
    if verbose:
        print(f"  base training windows: {N}  latent {tuple(ZW.shape[1:])}")

    for p in wm.predictor.parameters():
        p.requires_grad_(True)
    for p in wm.readout.parameters():
        p.requires_grad_(True)
    wm.predictor.train()
    wm.readout.train()
    # The predictor and the readout are optimised SEPARATELY.
    #
    # Why: an earlier version used ONE shared optimizer on
    # `loss_pred + loss_read`. The readout starts with an MSE in the hundreds (it
    # regresses physical quantities in metres and m/s) while the predictor's
    # latent MSE is ~1, so the readout gradient dominated and the predictor loss
    # went UP over training (measured: 1.137 -> 2.305 -> 1.999). Separate
    # optimizers let each component improve monotonically instead of trading off.
    opt_pred = torch.optim.Adam(wm.predictor.parameters(), lr=lr)
    opt_read = torch.optim.Adam(wm.readout.parameters(), lr=lr_readout)

    hist = []
    for ep_i in range(epochs):
        perm = rs.permutation(N)
        run_pred, run_read, nb = 0.0, 0.0, 0
        for i in range(0, N, batch_size):
            idx = torch.tensor(perm[i:i + batch_size], dtype=torch.long)
            zb, ab, tb, gb = ZW[idx].to(device), AW[idx].to(device), \
                TW[idx].to(device), GW[idx].to(device)

            # --- predictor step: latent 1-step MSE, stop-gradient target -----
            opt_pred.zero_grad()
            pred = wm.predictor(zb, ab)
            loss_pred = F.mse_loss(pred, tb.detach())
            loss_pred.backward()
            opt_pred.step()

            # --- readout step: geometry from the DETACHED prediction ---------
            # Detached so the readout cannot bend the predictor's representation
            # to make its own regression easier, which would defeat the point of
            # section 10.3's decision-utility chain.
            #
            # MASKED LOSS (v2 semantics). `GW_mask` marks which target entries are REAL
            # observations. An absent leader cannot be encoded as a sentinel distance
            # (v1 used 60.0, indistinguishable from a genuine 60 m gap) nor as 0.0 (a 0 m
            # gap is a collision), so the mask is the only correct representation and the
            # loss must honour it: masked-out entries contribute no gradient.
            #
            # The mask is OPTIONAL and defaults to None, in which case the original
            # unmasked MSE is used unchanged, so v1 behaviour is untouched.
            opt_read.zero_grad()
            geo = wm.readout(pred.detach())
            if GW_mask is not None:
                gmb = GW_mask[idx].to(device)
                se = (geo - gb) ** 2 * gmb
                loss_read = se.sum() / gmb.sum().clamp(min=1.0)
            else:
                loss_read = F.mse_loss(geo, gb)
            loss_read.backward()
            opt_read.step()

            run_pred += float(loss_pred.item()) * len(idx)
            run_read += float(loss_read.item()) * len(idx)
            nb += len(idx)
        hist.append({"epoch": ep_i, "pred": run_pred / nb, "readout": run_read / nb})
        if verbose:
            print(f"  epoch {ep_i}: pred MSE {hist[-1]['pred']:.6f}   "
                  f"readout MSE {hist[-1]['readout']:.6f}")

    wm.predictor.eval()
    # ---- section 6.4: the readout is now frozen for the rest of the study ----
    wm.readout.freeze()
    return hist
