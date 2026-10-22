"""Generate INDEPENDENT probe data for E4 (protocol §9.3).

Protocol §9.3 requires, per seed and per probe:

  * `probe_adapt` : ~10,000 real transitions used only to train the isolated probe copy
  * `probe_eval`  : ~200 independent fixed episodes used only for scoring
  * neither may exist in the main experience stream

The previous development shortcut reused the M0 A-mechanism segments as `probe_adapt`
(scripts/run_probes.py line ~88). That is wrong for two reasons: the adaptation data was
not independent, and it was mechanism A rather than the probe mechanism. This module
replaces it with real collection under the probe regimes, using a dedicated RNG stream
so the data is reproducible and disjoint from any main-stream generator.

The RNG is derived from (seed, probe_id) so that no two probes can share segments, and
so the main stream (seeded `seed*2+1` / `seed*2+2`) can never collide with it.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import regimes as rg  # noqa: E402
from src import sumo_env as se  # noqa: E402
from src.stream import (  # noqa: E402
    OBS_DIM,
    SEG_STATES,
    SEG_TRANSITIONS,
    EpisodeSegmentBuilder,
    Segment,
    Transition,
    collection_policy,
)

# Distinct, documented RNG stream offsets. The main causal stream uses seed*2+1 and
# seed*2+2, so probe streams start well clear of those.
PROBE_RNG_SALT = 0x9E3779B9
MAX_STEPS_PER_EPISODE = se.MAX_EPISODE_STEPS


def _probe_rng(seed: int, probe_id: str) -> np.random.Generator:
    """Deterministic, probe-specific RNG that cannot collide with the main stream."""
    salt = int(hashlib.sha256(probe_id.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng((int(seed) * 7919 + salt + PROBE_RNG_SALT) % (2**63 - 1))


def collect_segments(
    probe_id: str,
    *,
    seed: int,
    n_transitions: int,
    backend: str = "sumo",
    episode_id_base: int = 0,
    arrival_id_base: int = 0,
) -> Tuple[List[Segment], Dict]:
    """Collect `n_transitions` real transitions under the probe mechanism.

    Returns (segments, audit). Segments obey the same <=50-transition / 51-state contract
    as the main stream and never span a reset (the builder enforces this).
    """
    if probe_id not in rg.ALL_REGIME_IDS:
        raise ValueError(f"unknown probe regime {probe_id!r}; "
                         f"known: {list(rg.ALL_REGIME_IDS)}")
    if n_transitions <= 0:
        raise ValueError("n_transitions must be positive")

    rng_env = _probe_rng(seed, probe_id + "/env")
    rng_collector = _probe_rng(seed, probe_id + "/collector")

    env = se.make_env(backend, regime=probe_id)
    builder = EpisodeSegmentBuilder()
    segments: List[Segment] = []
    episode_id = episode_id_base
    arrival = arrival_id_base
    n_episodes = 0
    n_emitted = 0
    reasons: Dict[str, int] = {}

    try:
        while n_emitted < n_transitions:
            init = se.InitCondition.sample(rng_env)
            obs = env.reset(probe_id, init)
            builder.start_episode(episode_id, obs)
            n_episodes += 1
            step = 0
            while step < MAX_STEPS_PER_EPISODE and n_emitted < n_transitions:
                remaining = n_transitions - n_emitted
                action = float(collection_policy(obs, rng_collector))
                next_obs, done, info = env.step(action)
                env_reason = str(info.get("termination_reason") or ("done" if done else "running"))
                # Exact budget: a segment may not exceed the remaining allowance, so the
                # collected transition count matches the requested count precisely instead
                # of overshooting by a whole episode. A capped segment is a budget cutoff,
                # not an environment terminal.
                capped = (not done) and remaining <= SEG_TRANSITIONS and step + 1 >= remaining
                if capped:
                    terminated, truncated, reason = False, True, "probe_budget_cutoff"
                else:
                    terminated = bool(done) and env_reason not in ("timeout", "collector_cutoff")
                    truncated = env_reason in ("timeout", "collector_cutoff")
                    reason = env_reason
                tr = Transition(
                    arrival_index=arrival,
                    block_index=0,
                    step_in_block=arrival,
                    episode_id=episode_id,
                    step_in_episode=step,
                    obs=np.asarray(obs, dtype=np.float32),
                    action_requested=action,
                    action_realized=float(info.get("action_realized", action)),
                    next_obs=np.asarray(next_obs, dtype=np.float32),
                    terminated=terminated,
                    truncated=truncated,
                    collector_cutoff=capped,
                    reason=reason,
                    regime_audit_only=probe_id,
                    episode_seed=int(seed),
                    init=init.to_dict() if hasattr(init, "to_dict") else {},
                )
                seg = builder.push(tr)
                obs = next_obs
                arrival += 1
                step += 1
                if seg is not None:
                    segments.append(seg)
                    n_emitted += seg.n_valid_steps
                    reasons[seg.reason_last] = reasons.get(seg.reason_last, 0) + 1
                    if n_emitted >= n_transitions:
                        break
                if done or capped:
                    break
            # Flush the tail. If the budget is already met, the tail still belongs to this
            # episode and is kept only when it does not exceed the requested total.
            tail_steps = len(builder._act)  # noqa: SLF001  (documented internal read)
            if tail_steps and (n_emitted + tail_steps) <= n_transitions:
                tail = builder.flush()
                if tail is not None:
                    segments.append(tail)
                    n_emitted += tail.n_valid_steps
                    reasons[tail.reason_last] = reasons.get(tail.reason_last, 0) + 1
            else:
                builder.flush()  # discard: would exceed the requested budget
            episode_id += 1
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    audit = {
        "probe_id": probe_id,
        "backend": backend,
        "seed": seed,
        "requested_transitions": int(n_transitions),
        "collected_valid_transitions": int(sum(s.n_valid_steps for s in segments)),
        "n_segments": len(segments),
        "n_episodes": n_episodes,
        "termination_reasons": reasons,
        "segments_hash": hash_segments(segments),
    }
    return segments, audit


def build_eval_panel(probe_id: str, *, seed: int, n_episodes: int,
                     backend: str = "sumo"):
    """Build an independent fixed prediction panel for scoring (protocol §9.3)."""
    from src.evaluate import build_prediction_panel

    rng = _probe_rng(seed, probe_id + "/eval")
    # build_prediction_panel already accepts an explicit seed; give it a probe-specific
    # one so the panel is disjoint from main-evaluation panels.
    panel_seed = int(rng.integers(0, 2**31 - 1))
    return build_prediction_panel(
        _panel_factory(backend), [probe_id], n_episodes, seed=panel_seed
    )


def _panel_factory(backend: str):
    """Return a callable matching whatever build_prediction_panel expects."""
    try:
        import inspect

        from src.evaluate import build_prediction_panel  # noqa: F401
        sig = inspect.signature(build_prediction_panel)
        first = next(iter(sig.parameters))
        if first in ("factory", "env_factory", "make_env_fn"):
            return lambda regime: se.make_env(backend, regime=regime)
    except Exception:  # noqa: BLE001
        pass
    return lambda regime: se.make_env(backend, regime=regime)


def hash_segments(segs: Sequence[Segment]) -> str:
    h = hashlib.sha256()
    for s in segs:
        h.update(s.content_key().encode("ascii"))
    return h.hexdigest()


def assert_disjoint(a: Sequence[Segment], b: Sequence[Segment]) -> None:
    """Two probe datasets must not share content (protocol §9.3 independence)."""
    ka = {s.content_key() for s in a}
    kb = {s.content_key() for s in b}
    overlap = ka & kb
    if overlap:
        raise AssertionError(f"probe datasets overlap on {len(overlap)} segments")


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="E4 independent probe data generator")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--seed", type=int, default=81101)
    ap.add_argument("--transitions", type=int, default=200)
    ap.add_argument("--probes", default="P1,P2")
    args = ap.parse_args()

    out = {}
    bank: Dict[str, List[Segment]] = {}
    for pid in args.probes.split(","):
        segs, audit = collect_segments(pid, seed=args.seed,
                                       n_transitions=args.transitions,
                                       backend=args.backend)
        bank[pid] = segs
        out[pid] = audit
        print(f"[{pid}] segments={audit['n_segments']} valid={audit['collected_valid_transitions']} "
              f"episodes={audit['n_episodes']} hash={audit['segments_hash'][:16]}")
        print(f"      reasons={audit['termination_reasons']}")

    ids = list(bank)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert_disjoint(bank[ids[i]], bank[ids[j]])
    print()
    print("probe datasets are pairwise disjoint: OK")

    # determinism: same seed must reproduce
    again, audit2 = collect_segments(ids[0], seed=args.seed,
                                     n_transitions=args.transitions,
                                     backend=args.backend)
    same = hash_segments(again) == out[ids[0]]["segments_hash"]
    print(f"determinism on re-run: {'OK' if same else 'FAILED'}")

    p = Path(__file__).with_name("probe_data_selftest.json")
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", p)
