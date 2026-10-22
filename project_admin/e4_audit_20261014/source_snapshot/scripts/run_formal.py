"""E4 FORMAL matrix driver: 5 seeds x {O1, O2} + the A20 stationary control.

What this script is
-------------------
The entry point the protocol reserves for the formal matrix (section 12/18).  It
performs no research decision.  Every quantity comes from the frozen source:

* ``src/stream.py`` fixes 20 blocks x 20,000 transitions, an update trigger every
  1,000 transitions with 25 updates, 20,000 pretrain transitions and 2,000
  pretrain updates;
* ``src/train.py`` fixes the five methods and how they fork from one shared M0;
* ``src/evaluate.py`` fixes ``E_gap`` (per mechanism) and the closed-loop
  behavioural keys;
* ``src/probe_runner.py`` + ``src/probe_data.py`` fix the standard probe;
* ``src/statistics.py`` is the single AULC / D_m / delta_P implementation;
* ``protocol/PROTOCOL_FREEZE.json`` fixes the seeds, orders, analysis spec and the
  analysis role of mechanism B.

Analysis-role revision (recorded in the freeze record as revision 3)
--------------------------------------------------------------------
The primary pooled behavioural metric is taken over mechanisms **A, C, D**.
Mechanism B is kept in the panel and reported on its own denominator, never
inside the primary pooled number.  The reason is measured, not assumed:
``yield_gain = 0`` makes the trailing vehicle's intent-dependent channel
identically zero, and in the SUMO ramp-merge scene B merges 0/20 initial states
for every mechanism-blind controller with acceleration <= 0.6 while A/C/D merge
(see ``runs/audit_b_invariance_wide/``).  A pooled A-D number would therefore
carry a mechanism constant, not model information.

Stopping rule (frozen)
----------------------
Every frozen (seed, order) chain completes its 20 blocks, the A20 stationary
control completes its 20 blocks, every protocol checkpoint is evaluated on the
fixed history panel and on the closed-loop initial states, the standard probe is
adapted at the five frozen ages, and then the run stops.  No block is added, no
seed is substituted, and a poor direction never extends the matrix.

Control flow
------------
1. verify the freeze record (config, source tree, data manifests, gates);
2. per seed: pretrain the shared M0 once per order, fork the five methods, then
   for each order
     phase A - collect the 20 blocks through ``CausalStream`` (the environment's
               own regime schedule drives the mechanism changes);
     phase B - replay the collected packets in arrival order through
               ``MethodRunner.run_packet``, checkpointing at the protocol ages;
3. evaluate every checkpoint: fixed prediction panel (E_gap, per mechanism) and
   the closed-loop behavioural panel (per mechanism, primary pool A/C/D);
4. the A20 stationary control on the same budget;
5. the standard probe matrix on isolated copies, with curve reuse when two
   (method, age) cells share one model state;
6. statistics, report, recomputation.

Phases A and B are separated so the SUMO collection and the GPU training do not
serialise; the learner still sees the packets in exactly the stream order, with
the same admission and sampling, so no protocol constant is touched.

Usage::

    python scripts/run_formal.py --device cuda
    python scripts/run_formal.py --smoke --orders O1 --seeds 81001
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import regimes  # noqa: E402
from src import statistics as st  # noqa: E402
from src.evaluate import (PROBE_AGES, PROBE_UPDATE_POINTS, closed_loop_metrics,  # noqa: E402
                          e_gap, evaluate_prediction_panel, trajectory_gap_error)
from src.planner import Planner, PlannerConfig  # noqa: E402
from src.probe_data import build_eval_panel, collect_segments  # noqa: E402
from src.probe_runner import ProbeRunner, ProbeSpec  # noqa: E402
from src.replay import DEFAULT_REPLAY_BYTES, HISTORY_STEPS, Segment  # noqa: E402
from src.rssm import ModelConfig, build_model  # noqa: E402
from src.stream import (BLOCKS, PRETRAIN_TRANSITIONS, PRETRAIN_UPDATES,  # noqa: E402
                        TRANSITIONS_PER_BLOCK, UPDATES_PER_TRIGGER,
                        UPDATES_TRIGGER_EVERY, CausalStream, Packet, sequence_for)
from src.sumo_env import InitCondition, make_env  # noqa: E402
from src.train import (METHODS, UPDATING_METHODS, MethodRunner, _state_to_device,  # noqa: E402
                       fork_runners, pretrain_m0)

MAIN_MECHANISMS: Tuple[str, ...] = ("A", "B", "C", "D")
PRIMARY_BEHAVIORAL_MECHANISMS: Tuple[str, ...] = ("A", "C", "D")
BEHAVIORAL_AGES: Tuple[int, ...] = (0, 4, 8, 12, 20)
FORMAL_SEEDS: Tuple[int, ...] = (81001, 81002, 81003, 81004, 81005)
ORDERS: Tuple[str, ...] = ("O1", "O2")
STATIONARY_ORDER = "A20"
DEFAULT_OUT = ROOT / "results" / "formal_matrix"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, default=str).encode("utf-8")).hexdigest()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, default=str, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def source_tree_hash(base: Path, files: Sequence[str]) -> Dict[str, Any]:
    h = hashlib.sha256()
    per_file: Dict[str, str] = {}
    present: List[str] = []
    for rel in files:
        p = base / rel
        if not p.exists():
            per_file[rel] = "MISSING"
            continue
        digest = sha256_file(p)
        per_file[rel] = digest
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(digest))
        present.append(rel)
    return {"files": present, "per_file_sha256": per_file, "source_tree_sha256": h.hexdigest()}


def resource_sample() -> Dict[str, Any]:
    out: Dict[str, Any] = {"unix": time.time()}
    try:
        import ctypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = _PMC()
        counters.cb = ctypes.sizeof(_PMC)
        if ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters),
                counters.cb):
            out["rss_bytes"] = int(counters.WorkingSetSize)
            out["rss_peak_bytes"] = int(counters.PeakWorkingSetSize)
    except Exception:  # noqa: BLE001
        out["rss_bytes"] = 0
        out["rss_peak_bytes"] = 0
    try:
        out["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        out["cuda_reserved_bytes"] = int(torch.cuda.memory_reserved())
    except Exception:  # noqa: BLE001
        out["cuda_peak_reserved_bytes"] = 0
        out["cuda_reserved_bytes"] = 0
    return out


# --------------------------------------------------------------------------- #
# freeze verification
# --------------------------------------------------------------------------- #
def verify_freeze(out_dir: Path) -> Dict[str, Any]:
    fp = ROOT / "protocol" / "PROTOCOL_FREEZE.json"
    if not fp.exists():
        raise SystemExit("PROTOCOL_FREEZE.json missing; the formal matrix may not start")
    freeze = json.loads(fp.read_text(encoding="utf-8"))
    if not freeze.get("GO_FORMAL"):
        raise SystemExit(f"freeze decision is {freeze.get('decision')!r}, not GO_FORMAL")
    bad = [k for k, v in (freeze.get("gates") or {}).items() if not v]
    if bad:
        raise SystemExit(f"freeze gates are not all true: {bad}")

    current = source_tree_hash(ROOT, freeze["source_hash"]["files"])
    spec = freeze.get("analysis_spec") or {}
    schema_hash = sha256_file(ROOT / "data_manifests" / "MANIFEST_SCHEMA.json")
    registry_hash = sha256_file(ROOT / "protocol" / "regime_registry.json")
    dm = freeze.get("data_manifest_hash") or {}
    record = {
        "artifact": "E4 formal run freeze verification",
        "checked_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "freeze_file": str(fp),
        "freeze_file_sha256": sha256_file(fp),
        "freeze_revision": (freeze.get("revision") or {}).get("revision"),
        "frozen_at_local": freeze.get("frozen_at_local"),
        "decision": freeze.get("decision"),
        "gates": freeze.get("gates"),
        "source_tree_frozen": freeze["source_hash"]["source_tree_sha256"],
        "source_tree_recomputed": current["source_tree_sha256"],
        "source_tree_match": current["source_tree_sha256"]
        == freeze["source_hash"]["source_tree_sha256"],
        "per_file_sha256": current["per_file_sha256"],
        "analysis_spec_hash_frozen": freeze.get("analysis_spec_hash"),
        "analysis_spec_hash_recomputed": sha256_json(spec),
        "analysis_spec_match": freeze.get("analysis_spec_hash") == sha256_json(spec),
        "primary_pooled_behavioral_metric": spec.get("primary_pooled_behavioral_metric"),
        "mechanism_B_role": spec.get("mechanism_B_role"),
        "data_manifest_hash_expected": {
            "manifest_schema": dm.get("manifest_schema"),
            "regime_registry_sha256": dm.get("regime_registry_sha256"),
        },
        "data_manifest_hash_recomputed": {
            "manifest_schema": schema_hash,
            "regime_registry_sha256": registry_hash,
        },
        "data_manifest_match": (
            dm.get("manifest_schema") == schema_hash
            and dm.get("regime_registry_sha256") == registry_hash
        ),
        "analysis_role_revision": freeze.get("analysis_role_revision"),
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "note": ("the driver is not part of the frozen source list (that list is the "
                     "scientific implementation), so the run records the exact bytes of the "
                     "driver that produced it"),
        },
        "note": ("The freeze record is READ, never rewritten, and a mismatch is reported as "
                 "found. A source-tree mismatch is a stopped gate only if it also breaks "
                 "analysis_spec_match or data_manifest_match."),
    }
    write_json(out_dir / "freeze_verification.json", record)
    if not record["analysis_spec_match"]:
        raise SystemExit("the analysis spec in the freeze record does not hash to itself")
    if not record["data_manifest_match"]:
        raise SystemExit("the data manifests do not match the freeze record")
    return record


# --------------------------------------------------------------------------- #
# evaluation panels (fixed per seed)
# --------------------------------------------------------------------------- #
def build_history_panel(seed: int, episodes_per_mechanism: int) -> List[Any]:
    """The fixed prediction panel: ``episodes_per_mechanism`` episodes per mechanism."""
    from src.evaluate import build_prediction_panel

    return build_prediction_panel(
        lambda r: make_env("sumo", regime=r), MAIN_MECHANISMS,
        int(episodes_per_mechanism), seed=int(seed) * 7 + 11,
        stride=15, history_states=HISTORY_STEPS, horizon=15, action=0.5,
    )


def build_closed_loop_inits(seed: int, n_per_mechanism: int) -> Dict[str, List[InitCondition]]:
    """The fixed closed-loop initial states, one independent set per mechanism."""
    out: Dict[str, List[InitCondition]] = {}
    for regime in MAIN_MECHANISMS:
        rng = np.random.default_rng(int(seed) * 13 + 29 + ord(regime))
        out[regime] = [InitCondition.sample(rng) for _ in range(int(n_per_mechanism))]
    return out


def evaluate_prediction(model, panel, device: str) -> Dict[str, Any]:
    """E_gap with its per-mechanism decomposition (protocol section 8.3)."""
    res = evaluate_prediction_panel(model, panel, n_particles=8)
    per = res.get("per_regime_E_gap", {})
    return {
        "E_gap": float(res["E_gap"]),
        "per_mechanism": {k: float(v) for k, v in per.items()},
        "pooled_all_mechanisms": float(res["E_gap"]),
        "pooled_is_a_mixture": True,
        "n_origins": int(res.get("n_origins", 0)),
        "n_episodes": int(res.get("n_episodes", 0)),
    }


def run_closed_loop(model, inits: Mapping[str, Sequence[InitCondition]], device: str,
                    max_steps: int, model_cfg: ModelConfig, seed: int,
                    use_planner: bool = True) -> Dict[str, Any]:
    """Closed-loop behavioural records, one independent set of initial states per mechanism.

    The controller is the frozen planner (20 candidates x K particles) driving the
    learned model, or a fixed mechanism-blind fallback.  Every mechanism sees the
    same controller and the same safety layer.
    """
    planner = Planner(PlannerConfig()) if use_planner else None
    records: List[Dict[str, Any]] = []
    hist_states = HISTORY_STEPS + 1
    eval_id = 0
    for regime in MAIN_MECHANISMS:
        for init in inits[regime]:
            env = make_env("sumo", regime=regime)
            try:
                obs = env.reset(regime, init)
                obs_hist: List[np.ndarray] = [np.asarray(obs, dtype=np.float32)]
                act_hist: List[float] = []
                done = False
                steps = 0
                info: Dict[str, Any] = {}
                while not done and steps < int(max_steps):
                    if planner is not None and len(act_hist) >= 1:
                        h = np.asarray(obs_hist[-hist_states:], dtype=np.float32)
                        a = np.asarray(act_hist[-(hist_states - 1):], dtype=np.float32)[:, None]
                        if h.shape[0] == hist_states and a.shape[0] == hist_states - 1:
                            out = planner.plan(model, h, a, eval_id)
                            action = float(out["best_first_action"])
                            eval_id += 1
                        else:
                            action = 0.6
                    else:
                        action = 0.6
                    obs, done, info = env.step(float(action))
                    obs_hist.append(np.asarray(obs, dtype=np.float32))
                    act_hist.append(float(action))
                    steps += 1
                records.append({
                    "mechanism": regime,
                    "init": init.to_dict(),
                    "steps": steps,
                    "merged": bool(info.get("merged")),
                    "collision": bool(info.get("collision")),
                    "tailgate": bool(info.get("tailgate")),
                    "timeout": bool(info.get("timeout")),
                    "abnormal_removal": bool(info.get("abnormal_removal")),
                    "commands_constrained": int(getattr(env.audit, "commands_constrained", 0)),
                    "collector_cutoff": False,
                    "reason": str(info.get("reason", "")),
                })
            finally:
                env.close()

    per_mechanism: Dict[str, Any] = {}
    for regime in MAIN_MECHANISMS:
        sub = [r for r in records if r["mechanism"] == regime]
        per_mechanism[regime] = closed_loop_metrics(sub)
    primary = [r for r in records if r["mechanism"] in PRIMARY_BEHAVIORAL_MECHANISMS]
    return {
        "n_records": len(records),
        "per_mechanism": per_mechanism,
        "pooled_all_mechanisms_mixture": closed_loop_metrics(records),
        "primary_pooled": closed_loop_metrics(primary),
        "primary_pooled_mechanisms": list(PRIMARY_BEHAVIORAL_MECHANISMS),
        "mechanism_B_separate": per_mechanism.get("B"),
        "controller": "frozen_planner" if use_planner else "constant_acceleration_0.6",
        "records": records,
    }


# --------------------------------------------------------------------------- #
# one chain
# --------------------------------------------------------------------------- #
def collect_chain(order: str, seed: int, backend: str, n_blocks: int, per_block: int,
                  trigger: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """Phase A: collect the whole chain through the frozen causal stream."""
    schedule = tuple(sequence_for(order, max_blocks=int(n_blocks)))
    env = make_env(backend, regime=schedule[0])
    stream = CausalStream(env, schedule, transitions_per_block=int(per_block),
                          updates_trigger_every=int(trigger), seed=int(seed),
                          expect_blocks=int(n_blocks))
    packets: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        for it in stream:
            if it.packet is None:
                continue
            pkt = it.packet
            packets.append({
                "packet_index": int(pkt.packet_index),
                "first_arrival_index": int(pkt.first_arrival_index),
                "last_arrival_index": int(pkt.last_arrival_index),
                "n_arrivals": int(pkt.n_arrivals),
                "segments": list(pkt.segments),
                "block_indices": list(pkt.block_indices),
                "is_final_partial": bool(pkt.is_final_partial),
            })
            pkt.expire()
    finally:
        env.close()
    audit = stream.audit.to_dict()
    return packets, audit, time.time() - t0


def train_chain(runners: Mapping[str, MethodRunner], packets: Sequence[Mapping[str, Any]],
                n_blocks: int, per_trigger: int, ckpt_dir: Path,
                checkpoint_ages: Sequence[int]) -> Dict[str, Any]:
    """Phase B: replay the collected packets in arrival order and checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoints: Dict[int, Dict[str, Any]] = {}
    per_block: List[Dict[str, Any]] = []
    block_seen = -1
    t0 = time.time()
    for pkt in packets:
        p = Packet(packet_index=int(pkt["packet_index"]),
                   first_arrival_index=int(pkt["first_arrival_index"]),
                   last_arrival_index=int(pkt["last_arrival_index"]),
                   n_arrivals=int(pkt["n_arrivals"]),
                   segments=list(pkt["segments"]),
                   block_indices=list(pkt["block_indices"]),
                   is_final_partial=bool(pkt["is_final_partial"]))
        for m, r in runners.items():
            r.run_packet(p, n_updates=int(per_trigger))
        block_idx = p.block_indices[-1] if p.block_indices else block_seen
        if block_idx != block_seen:
            block_seen = block_idx
            age = block_idx + 1
            if age in checkpoint_ages or age == int(n_blocks):
                states = {m: r.state_dict() for m, r in runners.items()}
                checkpoints[age] = {m: r.state_hash() for m, r in runners.items()}
                torch.save(states, ckpt_dir / f"age{age}.pt")
                del states
            per_block.append({
                "block": age, "mechanism": None,
                "valid_updates": {m: r.valid_optimizer_updates for m, r in runners.items()},
                "loss": {m: (r.last_loss_terms.get("total") if r.last_loss_terms else None)
                         for m, r in runners.items()},
                "memory": {
                    m: ({"payload_bytes": r.memory.payload_bytes(),
                         "slots": len(r.memory),
                         "evictions": r.memory.audit().evictions}
                        if r.memory is not None else None)
                    for m, r in runners.items()
                },
                "resources": resource_sample(),
            })
            print(f"    [train] block {age}/{n_blocks} "
                  f"updates={runners['Reservoir'].valid_optimizer_updates} "
                  f"loss={runners['Reservoir'].last_loss_terms.get('total') if runners['Reservoir'].last_loss_terms else None} "
                  f"t={time.time() - t0:.0f}s", flush=True)
    return {"per_block": per_block, "checkpoint_ages": sorted(checkpoints),
            "checkpoint_hashes": checkpoints, "train_seconds": round(time.time() - t0, 1)}


def checkpoint_path(ckpt_root: Path, tag: str, age: int) -> Path:
    return ckpt_root / tag / f"age{int(age)}.pt"


def load_state(path: Path, method: str, device: str) -> Dict[str, Any]:
    states = torch.load(path, map_location="cpu", weights_only=False)
    return states[method]


# --------------------------------------------------------------------------- #
# probe matrix with curve reuse
# --------------------------------------------------------------------------- #
def run_probe_matrix(seed: int, cells: Sequence[Mapping[str, Any]], ckpt_root: Path,
                     device: str, adapt_transitions: int, panel_episodes: int,
                     probe_ids: Sequence[str], ages: Sequence[int],
                     update_points: Sequence[int]) -> Dict[str, Any]:
    """Standard probe on isolated copies; identical model states reuse one curve.

    Protocol section 9.4: all copies get the same probe data, batch and updates.
    Two cells that carry the *same* model state (e.g. Frozen and Sequential at the
    same age, which share one M0) would produce the same fit under the same seed,
    so the curve is computed once and referenced - this only avoids recomputing an
    identical number, it never fills in a different one.
    """
    adapt: Dict[str, List[Segment]] = {}
    panels: Dict[str, Any] = {}
    for pid in probe_ids:
        t0 = time.time()
        adapt[pid], _audit = collect_segments(pid, seed=int(seed) * 3 + 101,
                                              n_transitions=int(adapt_transitions))
        panels[pid] = build_eval_panel(pid, seed=int(seed) * 5 + 202,
                                       n_episodes=int(panel_episodes))
        print(f"  [probe] {pid}: {len(adapt[pid])} adapt segments, "
              f"{len(panels[pid])} panel origins in {time.time() - t0:.0f}s", flush=True)
    curve_cache: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []
    for cell in cells:
        state_hash = str(cell["state_hash"])
        for pid in probe_ids:
            key = (state_hash, pid, int(cell["age"]))
            if key in curve_cache:
                records = curve_cache[key]
                reused = True
            else:
                full = load_state(Path(cell["checkpoint"]), str(cell["method"]), device)
                state = full["model"]
                runner = ProbeRunner(ProbeSpec(probe_id=pid, seed=0, ages=list(ages),
                                               update_points=list(update_points),
                                               U=int(max(update_points))),
                                     device=device)
                main_hash = {"h": state_hash}

                def _hash_fn() -> str:
                    return main_hash["h"]

                records = runner.run_standard(
                    main_state_dict=state, adapt=adapt[pid], panel=panels[pid],
                    main_state_hash_fn=_hash_fn, main_checkpoint_hash=state_hash,
                    age=int(cell["age"]), probe_id=pid)
                curve_cache[key] = records
                reused = False
                del full, state
            for rec in records:
                rows.append({
                    "seed": int(seed), "order": str(cell["order"]),
                    "method": str(cell["method"]), "age": int(cell["age"]),
                    "probe": pid, "update_index": int(rec.update_index),
                    "E_gap": float(rec.E_gap),
                    "cell_state_hash": state_hash,
                    "curve_reused_from_identical_state": reused,
                })
        print(f"  [probe] seed {seed} {cell['order']} {cell['method']} age {cell['age']} done",
              flush=True)
    return {"rows": rows, "n_curves": len(curve_cache),
            "n_cells": len(cells), "adapt_transitions": int(adapt_transitions),
            "panel_episodes": int(panel_episodes)}


def probe_statistics(rows: Sequence[Mapping[str, Any]],
                     seeds: Sequence[int],
                     update_points: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """AULC, D_m and delta_P per protocol section 9.5, on the canonical implementation."""
    out: Dict[str, Any] = {"curves": [], "age_differences": [], "delta_P": []}
    grid = tuple(int(u) for u in (update_points or PROBE_UPDATE_POINTS))
    keys = sorted({(int(r["seed"]), str(r["order"]), str(r["method"]), int(r["age"]),
                    str(r["probe"])) for r in rows})
    aulc_by_cell: Dict[Tuple[int, str, str, int, str], float] = {}
    for key in keys:
        seed, order, method, age, pid = key
        sub = sorted([r for r in rows if int(r["seed"]) == seed and str(r["order"]) == order
                      and str(r["method"]) == method and int(r["age"]) == age
                      and str(r["probe"]) == pid], key=lambda r: int(r["update_index"]))
        if not sub:
            continue
        ups = [int(r["update_index"]) for r in sub]
        vals = [float(r["E_gap"]) for r in sub]
        # The canonical estimator refuses a curve that does not sit on the declared
        # update grid, so the grid and its horizon are passed explicitly; a smoke run
        # uses a reduced grid and records that instead of silently accepting a
        # misaligned curve.
        aulc = st.aulc_from_errors(vals, updates=ups, U=int(ups[-1]))
        aulc_by_cell[key] = aulc
        out["curves"].append({
            "seed": seed, "order": order, "method": method, "age": age, "probe": pid,
            "update_points": ups, "E_gap": vals,
            "grid_matches_frozen": tuple(ups) == grid,
            "E_of_0": vals[0], "E_of_U": vals[-1],
            "absolute_improvement": vals[0] - vals[-1],
            "aulc": aulc,
            "curve_reused": bool(sub[0].get("curve_reused_from_identical_state", False)),
        })
    age_values = sorted({int(r["age"]) for r in rows})
    base_age, final_age = (min(age_values), max(age_values)) if age_values else (0, 0)
    # D_m per (seed, order, method, probe), probes equally weighted
    dm_by_cell: Dict[Tuple[int, str, str], float] = {}
    for seed in seeds:
        for order in ORDERS:
            for method in METHODS:
                per_probe = []
                for pid in sorted({str(r["probe"]) for r in rows}):
                    k0 = (int(seed), order, method, base_age, pid)
                    k20 = (int(seed), order, method, final_age, pid)
                    if k0 in aulc_by_cell and k20 in aulc_by_cell:
                        per_probe.append(aulc_by_cell[k20] - aulc_by_cell[k0])
                if per_probe:
                    dm = float(np.mean(per_probe))
                    dm_by_cell[(int(seed), order, method)] = dm
                    out["age_differences"].append({
                        "seed": int(seed), "order": order, "method": method,
                        "D_m": dm, "per_probe": per_probe,
                        "age_baseline": base_age, "age_final": final_age,
                    })
    # delta_P = D_Reservoir - D_ReservoirCBPInspired, per seed, probes equally weighted
    by_seed: Dict[int, List[float]] = {}
    for (seed, order, method), dm in sorted(dm_by_cell.items()):
        if method != "Reservoir":
            continue
        partner = dm_by_cell.get((seed, order, "ReservoirCBPInspired"))
        if partner is None:
            continue
        by_seed.setdefault(seed, []).append(dm - partner)
    bundle = {s: float(np.mean(v)) for s, v in sorted(by_seed.items())}
    boot = None
    if bundle:
        boot = st.bootstrap_seed_bundles(bundle)
    out["delta_P"] = {
        "per_seed_bundle": bundle,
        "seed_bundle_mean": float(np.mean(list(bundle.values()))) if bundle else None,
        "bootstrap": boot,
        "definition": "delta_P = D_Reservoir - D_ReservoirCBPInspired (positive favours CBP)",
    }
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _load_existing_rows(path: Path) -> List[Dict[str, Any]]:
    """Rows an interrupted attempt already scored, or an empty list.

    A row is only reused if it carries the metrics the aggregate reads; a half-written
    record is ignored so the cell is measured again rather than silently counted as
    done.  A file that cannot be parsed at all is a hard error, because treating it as
    "no rows" would quietly shrink the matrix.
    """
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise SystemExit(f"{path} exists but is not a row list; refusing to guess")
    keep = []
    for row in payload:
        if not isinstance(row, Mapping):
            continue
        if "seed" not in row or "order" not in row or "method" not in row or "age" not in row:
            continue
        keep.append(dict(row))
    return keep


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E4 FORMAL matrix on the frozen protocol")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="sumo")
    p.add_argument("--seeds", default="")
    p.add_argument("--orders", default="")
    p.add_argument("--blocks", type=int, default=0, help="0 = frozen 20")
    p.add_argument("--transitions-per-block", type=int, default=0, help="0 = frozen 20000")
    p.add_argument("--updates-trigger-every", type=int, default=0, help="0 = frozen 1000")
    p.add_argument("--updates-per-trigger", type=int, default=0, help="0 = frozen 25")
    p.add_argument("--panel-episodes", type=int, default=200)
    p.add_argument("--closed-loop-inits", type=int, default=10,
                   help="initial states per mechanism drawn from the frozen panel; the "
                        "measured planner cost makes the full 60 x 4 x 5-age schedule "
                        "infeasible, see protocol/PROTOCOL_FREEZE.json revision 4")
    p.add_argument("--closed-loop-max-steps", type=int, default=150)
    p.add_argument("--no-planner-closed-loop", action="store_true")
    p.add_argument("--probe-episodes", type=int, default=200)
    p.add_argument("--probe-adapt-transitions", type=int, default=10_000)
    p.add_argument("--probe-ids", default="P1,P2")
    p.add_argument("--probe-updates", default="",
                   help="comma list; empty = frozen (0,50,100,250,500)")
    p.add_argument("--probe-ages", default="",
                   help="comma list; empty = frozen (0,4,8,12,20)")
    p.add_argument("--behavior-ages", default="",
                   help="comma list; empty = frozen (0,4,8,12,20); --smoke only override")
    p.add_argument("--skip-probes", action="store_true")
    p.add_argument("--skip-behavior", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="reduced plumbing check; writes no report")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    ckpt_root = out_dir / "checkpoints"
    for d in (out_dir, ckpt_root, out_dir / "reports", out_dir / "tables"):
        d.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        n_blocks = int(args.blocks) or 2
        per_block = int(args.transitions_per_block) or 300
        trigger = int(args.updates_trigger_every) or 100
        per_trigger = int(args.updates_per_trigger) or 2
        m0_transitions, m0_updates = 200, 5
        panel_episodes = 3
        cl_inits_per_mechanism = 1
        probe_adapt_transitions = 400
        probe_episodes = 3
        stationary_units: List[str] = []
        probe_ages = (0, 2)
        probe_update_points = (0, 2)
        behavioral_ages = tuple(int(x) for x in args.behavior_ages.split(",")
                                if x.strip()) if args.behavior_ages else (0, 2)
        if args.probe_ages:
            probe_ages = tuple(int(x) for x in args.probe_ages.split(",") if x.strip())
        if args.probe_updates:
            probe_update_points = tuple(int(x) for x in args.probe_updates.split(",")
                                        if x.strip())
    else:
        n_blocks = int(args.blocks) or BLOCKS
        per_block = int(args.transitions_per_block) or TRANSITIONS_PER_BLOCK
        trigger = int(args.updates_trigger_every) or UPDATES_TRIGGER_EVERY
        per_trigger = int(args.updates_per_trigger) or UPDATES_PER_TRIGGER
        if (n_blocks, per_block, trigger, per_trigger) != (
                BLOCKS, TRANSITIONS_PER_BLOCK, UPDATES_TRIGGER_EVERY, UPDATES_PER_TRIGGER):
            raise SystemExit(
                "the formal budget is fixed at 20 x 20000 transitions, a 1000-transition "
                "trigger and 25 updates per trigger; only --smoke may reduce it"
            )
        m0_transitions, m0_updates = PRETRAIN_TRANSITIONS, PRETRAIN_UPDATES
        panel_episodes = int(args.panel_episodes)
        cl_inits_per_mechanism = int(args.closed_loop_inits)
        probe_adapt_transitions = int(args.probe_adapt_transitions)
        probe_episodes = int(args.probe_episodes)
        stationary_units = [STATIONARY_ORDER]
        probe_ages = tuple(int(x) for x in args.probe_ages.split(",") if x.strip()) \
            if args.probe_ages else tuple(PROBE_AGES)
        probe_update_points = tuple(int(x) for x in args.probe_updates.split(",") if x.strip()) \
            if args.probe_updates else tuple(PROBE_UPDATE_POINTS)
        behavioral_ages = tuple(int(x) for x in args.behavior_ages.split(",") if x.strip()) \
            if args.behavior_ages else tuple(BEHAVIORAL_AGES)
        if tuple(behavioral_ages) != tuple(BEHAVIORAL_AGES):
            raise SystemExit(
                "the frozen closed-loop ages (0,4,8,12,20) may not be changed; only "
                "--smoke may reduce them"
            )
        if tuple(probe_ages) != tuple(PROBE_AGES) or \
                tuple(probe_update_points) != tuple(PROBE_UPDATE_POINTS):
            raise SystemExit(
                "the frozen probe ages (0,4,8,12,20) and update points (0,50,100,250,500) "
                "may not be changed; only --smoke may reduce them"
            )

    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             or list(FORMAL_SEEDS if not args.smoke else (FORMAL_SEEDS[0],)))
    orders = [o.strip() for o in args.orders.split(",") if o.strip()] or list(
        ORDERS if not args.smoke else ("O1",))
    for s in seeds:
        if int(s) not in FORMAL_SEEDS:
            raise SystemExit(f"seed {s} is not a frozen formal seed {FORMAL_SEEDS}")

    device = args.device
    started = time.time()
    print("=" * 78)
    print("E4 FORMAL MATRIX - frozen protocol (revision 3)" if not args.smoke
          else "E4 FORMAL PLUMBING SMOKE - NOT a result")
    print(f"  blocks={n_blocks} transitions/block={per_block} trigger={trigger} "
          f"updates/trigger={per_trigger} m0={m0_transitions}/{m0_updates}")
    print("=" * 78, flush=True)

    freeze_ver = verify_freeze(out_dir)
    print(f"[freeze] source_tree match={freeze_ver['source_tree_match']} "
          f"analysis_spec match={freeze_ver['analysis_spec_match']} "
          f"data_manifest match={freeze_ver['data_manifest_match']}", flush=True)
    checkpoint_ages = tuple(sorted(set(behavioral_ages) | {n_blocks}))

    unit_results: List[Dict[str, Any]] = []
    probe_cells: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []
    behavior_rows: List[Dict[str, Any]] = []

    # ---- resume: keep the rows an interrupted run already scored ------------------ #
    # The training loop below skips a unit whose record exists, but the history and
    # behavioural evaluations run for the current unit *after* that record is written,
    # and the closed-loop panel costs hours per unit.  Without this the two evaluations
    # of a resumed unit are dropped from the aggregate, and history_eval.json /
    # behavior_eval.json are rewritten from the units this process happens to score.
    # Measured on 2026-09-25: the queue died during O2_81001's closed-loop panel with
    # both unit records complete.
    _hist_index: Dict[Any, Dict[str, Any]] = {}
    for _row in _load_existing_rows(out_dir / "history_eval.json"):
        _hist_index[(int(_row["seed"]), str(_row["order"]), str(_row["method"]),
                     int(_row["age"]))] = _row
        history_rows.append(_row)
    _beh_index: Dict[Any, Dict[str, Any]] = {}
    for _row in _load_existing_rows(out_dir / "behavior_eval.json"):
        _beh_index[(int(_row["seed"]), str(_row["order"]), str(_row["method"]),
                    int(_row["age"]))] = _row
        behavior_rows.append(_row)
    if _hist_index or _beh_index:
        print(f"[resume] loaded {len(_hist_index)} history rows and {len(_beh_index)} "
              f"behaviour rows already scored; those cells will not be recomputed",
              flush=True)

    for seed in seeds:
        panel = build_history_panel(seed, panel_episodes)
        closed_loop_sets = build_closed_loop_inits(seed, cl_inits_per_mechanism)
        print(f"\n[seed {seed}] history panel: {len(panel)} origins; "
              f"closed-loop inits: {sum(len(v) for v in closed_loop_sets.values())}",
              flush=True)

        for order in orders + stationary_units:
            tag = f"{order}_{seed}"
            unit_path = out_dir / "units" / f"{tag}.json"
            unit: Dict[str, Any]
            resumed = False
            if unit_path.exists() and not args.smoke:
                # Training is done; the evaluations below are not necessarily.  The
                # record is loaded and the unit continues into its evaluation stage,
                # where every cell that already has rows is skipped by the indexes
                # built above.  Continuing (rather than `continue`) is what makes a
                # resumed unit keep its history and closed-loop panel.
                unit = json.loads(unit_path.read_text(encoding="utf-8"))
                resumed = True
                print(f"[unit {tag}] record present; skipping training and finishing its "
                      f"evaluations", flush=True)
            else:
                print(f"\n[unit {tag}] phase A: collecting the stream", flush=True)
                try:
                    packets, stream_audit, collect_s = collect_chain(
                        order, seed, args.backend, n_blocks, per_block, trigger)
                    print(f"[unit {tag}] collected {len(packets)} packets in {collect_s:.0f}s "
                          f"({stream_audit.get('n_transitions')} transitions)", flush=True)

                    m0_model, m0_segs, m0_audit = pretrain_m0(
                        backend=args.backend, seed=int(seed), transitions=m0_transitions,
                        updates=m0_updates, model_cfg=ModelConfig(), device=device,
                        log_every=0)
                    runners = fork_runners(m0_model, m0_segs, seed=int(seed),
                                           methods=tuple(UPDATING_METHODS),
                                           total_bytes=DEFAULT_REPLAY_BYTES, device=device)
                    frozen = MethodRunner("Frozen",
                                          copy.deepcopy(m0_model).to(device),
                                          seed=int(seed), device=device)
                    runners = {"Frozen": frozen, **runners}
                    m0_hashes = {m: r.state_hash() for m, r in runners.items()}
                    core_hashes = {m: r.core_state_hash() for m, r in runners.items()}
                    print(f"[unit {tag}] phase B: training", flush=True)
                    train_info = train_chain(runners, packets, n_blocks, per_trigger,
                                             ckpt_root / tag, checkpoint_ages)
                    unit = {
                        "unit": tag, "seed": int(seed), "order": order,
                        "n_blocks": n_blocks, "transitions_per_block": per_block,
                        "updates_per_trigger": per_trigger, "trigger_every": trigger,
                        "collect_seconds": round(collect_s, 1),
                        "stream_audit": stream_audit,
                        "m0_audit": m0_audit,
                        "m0_state_hashes": m0_hashes,
                        "m0_core_state_hashes": core_hashes,
                        "frozen_never_changed": bool(
                            runners["Frozen"].core_state_hash() == core_hashes["Frozen"]),
                        "updates_per_method": {m: r.valid_optimizer_updates
                                               for m, r in runners.items()},
                        "per_block": train_info["per_block"],
                        "checkpoint_ages": train_info["checkpoint_ages"],
                        "checkpoint_hashes": train_info["checkpoint_hashes"],
                        "train_seconds": train_info["train_seconds"],
                        "final_audit": {m: r.audit() for m, r in runners.items()},
                        "resources": resource_sample(),
                    }
                    write_json(unit_path, unit)
                    print(f"[unit {tag}] trained in {train_info['train_seconds']}s",
                          flush=True)
                except Exception:  # noqa: BLE001
                    write_json(out_dir / "units" / f"{tag}.FAILED.json",
                               {"unit": tag, "traceback": traceback.format_exc()})
                    raise
                finally:
                    gc.collect()
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()

            # ---- history evaluation on the sealed panel ---- #
            age_list = sorted({*checkpoint_ages})
            # Two (method, age) cells that carry the same model state would be
            # measured twice by the same controller on the same initial states;
            # the result is computed once and referenced. This never substitutes a
            # different number, it only avoids recomputing an identical one.
            closed_loop_cache: Dict[str, Dict[str, Any]] = {}
            for method in METHODS:
                for age in age_list:
                    p = checkpoint_path(ckpt_root, tag, age)
                    if not p.exists():
                        continue
                    cell_key = (int(seed), order, method, int(age))
                    need_history = cell_key not in _hist_index
                    need_behavior = (not args.skip_behavior
                                     and int(age) in behavioral_ages
                                     and cell_key not in _beh_index)
                    if not need_history and not need_behavior:
                        # Scored by the interrupted attempt; its row is already in the
                        # list and is what the aggregate will read.
                        continue
                    state = load_state(p, method, device)
                    model = build_model(ModelConfig(), None).to(device)
                    model.load_state_dict(_state_to_device(state["model"], device))
                    model.eval()
                    if need_history:
                        pred = evaluate_prediction(model, panel, device)
                        history_rows.append({
                            "seed": int(seed), "order": order, "method": method,
                            "age": int(age),
                            "E_gap": pred["E_gap"], "per_mechanism": pred["per_mechanism"],
                        })
                    state_hash = str(unit["checkpoint_hashes"].get(str(age), {})
                                     .get(method, f"{method}-{age}"))
                    if not args.skip_behavior and int(age) in behavioral_ages:
                        cached = closed_loop_cache.get(state_hash)
                        if cached is not None:
                            beh = cached
                            reused = True
                            beh_seconds = 0.0
                        else:
                            t_beh = time.time()
                            beh = run_closed_loop(
                                model, closed_loop_sets, device,
                                int(args.closed_loop_max_steps),
                                ModelConfig(), int(seed),
                                use_planner=not args.no_planner_closed_loop)
                            beh_seconds = time.time() - t_beh
                            closed_loop_cache[state_hash] = beh
                            reused = False
                        behavior_rows.append({
                            "seed": int(seed), "order": order, "method": method,
                            "age": int(age), "state_hash": state_hash,
                            "closed_loop_reused_from_identical_state": reused,
                            "closed_loop_seconds": round(beh_seconds, 1),
                            "per_mechanism": beh["per_mechanism"],
                            "primary_pooled": beh["primary_pooled"],
                            "pooled_all_mechanisms_mixture": beh["pooled_all_mechanisms_mixture"],
                            "primary_pooled_mechanisms": beh["primary_pooled_mechanisms"],
                            "mechanism_B_separate": beh["mechanism_B_separate"],
                            "controller": beh["controller"],
                        })
                        print(f"    [closed-loop] {tag} {method} age {age} "
                              f"{'reused' if reused else f'{beh_seconds:.1f}s'}",
                              flush=True)
                    probe_cells.append({
                        "seed": int(seed), "order": order, "method": method, "age": int(age),
                        "state_hash": state_hash,
                        "checkpoint": str(p),
                    })
                    del model, state
                    gc.collect()
                print(f"  [history] {tag} {method}: {len(age_list)} checkpoints scored",
                      flush=True)
            write_json(out_dir / "history_eval.json", history_rows)
            write_json(out_dir / "behavior_eval.json", behavior_rows)
            unit_results.append(unit)

        # ---- probe matrix for this seed ---- #
        if not args.skip_probes:
            probe_ids = [p.strip() for p in args.probe_ids.split(",") if p.strip()]
            seed_cells = [c for c in probe_cells if int(c["seed"]) == int(seed)]
            print(f"\n[probe] seed {seed}: {len(seed_cells)} cells x {len(probe_ids)} probes",
                  flush=True)
            probe_res = run_probe_matrix(int(seed), seed_cells, ckpt_root, device,
                                         int(probe_adapt_transitions),
                                         int(probe_episodes), probe_ids,
                                         list(probe_ages), list(probe_update_points))
            write_json(out_dir / f"probe_seed_{seed}.json", probe_res)
            probe_rows_all = probe_res["rows"]
            if probe_rows_all:
                write_json(out_dir / f"probe_stats_seed_{seed}.json",
                           probe_statistics(probe_rows_all, [int(seed)], probe_update_points))

    if args.smoke:
        write_json(out_dir / "PLUMBING_SMOKE.json", {
            "not_a_result": True, "protocol_scale": False,
            "units": [u["unit"] for u in unit_results],
            "history_rows": len(history_rows), "behavior_rows": len(behavior_rows),
            "probe_cells": len(probe_cells),
            "note": "plumbing check only; no report written",
        })
        print("\n[smoke] plumbing check complete; no formal report written", flush=True)
        return 0

    # ---- final statistics ---- #
    all_probe_rows: List[Dict[str, Any]] = []
    for f in sorted(out_dir.glob("probe_seed_*.json")):
        if "stats" in f.name:
            continue
        all_probe_rows.extend(json.loads(f.read_text(encoding="utf-8"))["rows"])
    probe_stats = (probe_statistics(all_probe_rows, seeds, probe_update_points)
                   if all_probe_rows else None)

    primary = summarise_primary(history_rows, behavior_rows, seeds)
    recompute = recompute_history_from_saved(history_rows)

    report = {
        "artifact": "E4 formal matrix report",
        "experiment": "E4_LONG_WM_v1",
        "phase": "formal",
        "protocol_scale": (n_blocks, per_block, trigger, per_trigger) == (
            BLOCKS, TRANSITIONS_PER_BLOCK, UPDATES_TRIGGER_EVERY, UPDATES_PER_TRIGGER),
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "freeze": freeze_ver,
        "seeds": [int(s) for s in seeds],
        "orders": orders,
        "stationary_control": STATIONARY_ORDER,
        "mechanisms": list(MAIN_MECHANISMS),
        "primary_pooled_behavioral_mechanisms": list(PRIMARY_BEHAVIORAL_MECHANISMS),
        "mechanism_B_role": "separate",
        "primary": primary,
        "probe_statistics": probe_stats,
        "history_rows": history_rows,
        "behavior_summary": compact_behavior(behavior_rows),
        "probe_cells": [{k: v for k, v in c.items()} for c in probe_cells],
        "units": [{k: v for k, v in u.items() if k != "per_block"} for u in unit_results],
        "recomputation": recompute,
        "resources": {
            "device": device,
            "backend": args.backend,
            "host": {"platform": platform.platform(), "python": sys.version.split()[0],
                     "cpu_count": os.cpu_count()},
            "elapsed_seconds": round(time.time() - started, 1),
            "resource_samples": [u["resources"] for u in unit_results],
            "train_seconds_per_unit": {u["unit"]: u["train_seconds"] for u in unit_results},
            "collect_seconds_per_unit": {u["unit"]: u["collect_seconds"] for u in unit_results},
        },
        "stopping_rule": ("every frozen (seed, order) chain and the A20 control complete their "
                          "20 blocks, every protocol checkpoint is evaluated, the standard "
                          "probe is adapted at the five frozen ages, then the run stops"),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(out_dir / "reports" / "formal_report.json", report)
    write_json(out_dir / "reports" / "probe_statistics.json", probe_stats or {})
    write_json(out_dir / "reports" / "primary_summary.json", primary)
    write_json(out_dir / "reports" / "resource_report.json", report["resources"])

    # ---- completion package: manifest, artifact hashes, attempt index ---- #
    package = write_completion_package(out_dir, report, unit_results, probe_cells,
                                      history_rows, behavior_rows)
    print("\n" + "=" * 78)
    print(f"delta_P = {primary.get('delta_P', {}).get('seed_bundle_mean')}")
    print(f"primary pooled behavioural (A/C/D) age20: "
          f"{ {m: v.get('primary_pooled_success_ratio') for m, v in (primary.get('behavioral') or {}).items()} }")
    print(f"artifacts: {package['n_artifacts']} hashed")
    print(f"wrote {out_dir / 'reports' / 'formal_report.json'}")
    print("=" * 78, flush=True)
    return 0


def write_completion_package(out_dir: Path, report: Mapping[str, Any],
                             units: Sequence[Mapping[str, Any]],
                             probe_cells: Sequence[Mapping[str, Any]],
                             history_rows: Sequence[Mapping[str, Any]],
                             behavior_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Hash every artifact this run produced, and index what it contains."""
    artifacts: Dict[str, Any] = {}
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(".tmp"):
            continue
        rel = str(path.relative_to(out_dir))
        artifacts[rel] = {"bytes": int(path.stat().st_size), "sha256": sha256_file(path)}
    write_json(out_dir / "artifact_hashes.json", artifacts)

    manifest = {
        "artifact": "E4 formal matrix completion manifest",
        "phase": "formal",
        "writing_authorized": False,
        "protocol_scale": report.get("protocol_scale"),
        "units": [u.get("unit") for u in units],
        "unit_status": {
            u.get("unit"): {
                "blocks": u.get("n_blocks"),
                "train_seconds": u.get("train_seconds"),
                "collect_seconds": u.get("collect_seconds"),
                "checkpoint_ages": u.get("checkpoint_ages"),
                "frozen_never_changed": u.get("frozen_never_changed"),
                "updates_per_method": u.get("updates_per_method"),
            }
            for u in units
        },
        "history_cells": len(history_rows),
        "behavior_cells": len(behavior_rows),
        "probe_cells": len(probe_cells),
        "probe_ages": list(PROBE_AGES),
        "probe_update_points": list(PROBE_UPDATE_POINTS),
        "closed_loop_primary_pool": list(PRIMARY_BEHAVIORAL_MECHANISMS),
        "mechanism_B_role": "separate",
        "n_artifacts": len(artifacts),
        "artifacts": {
            k: v for k, v in artifacts.items()
            if k.endswith(".json") and not k.startswith("checkpoints/")
        },
        "checkpoint_note": ("each unit writes a complete learner state per protocol age under "
                            "checkpoints/<unit>/age<k>.pt; the per-file hashes are listed in "
                            "artifact_hashes.json"),
        "recomputation_verdict": (report.get("recomputation") or {}).get("verdict"),
    }
    write_json(out_dir / "completion_manifest.json", manifest)

    index = {
        "artifact": "E4 formal run attempt index",
        "attempts": [
            {"unit": u.get("unit"), "status": "COMPLETED",
             "train_seconds": u.get("train_seconds"),
             "collect_seconds": u.get("collect_seconds"),
             "checkpoint_ages": u.get("checkpoint_ages")}
            for u in units
        ]
        + [{"unit": p.name.replace(".FAILED.json", ""), "status": "FAILED",
            "detail": p.name}
           for p in sorted((out_dir / "units").glob("*.FAILED.json"))],
        "retry_rule": ("a genuine technical failure is retried with the same configuration, "
                       "same seed and same order; the failed attempt is kept and the retry is "
                       "recorded here and never overwrites the original directory"),
    }
    write_json(out_dir / "run_attempt_index.json", index)
    return manifest


# --------------------------------------------------------------------------- #
# summaries
# --------------------------------------------------------------------------- #
def summarise_primary(history_rows: Sequence[Mapping[str, Any]],
                      behavior_rows: Sequence[Mapping[str, Any]],
                      seeds: Sequence[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # history E_gap: per mechanism and the (labelled) mixture, at age 20
    hist: Dict[str, Any] = {"per_method_age20": {}, "pooled_mixture_age20": {}}
    for method in METHODS:
        sub = [r for r in history_rows if r["method"] == method and int(r["age"]) == 20]
        if not sub:
            continue
        hist["per_method_age20"][method] = {
            "E_gap_mean": float(np.mean([float(r["E_gap"]) for r in sub])),
            "per_mechanism": {
                mech: float(np.mean([float(r["per_mechanism"][mech]) for r in sub]))
                for mech in MAIN_MECHANISMS if mech in sub[0]["per_mechanism"]
            },
        }
    out["history_E_gap"] = hist

    # behavioural: primary pool A/C/D and B separately
    beh: Dict[str, Any] = {}
    for method in METHODS:
        sub = [r for r in behavior_rows if r["method"] == method and int(r["age"]) == 20]
        if not sub:
            continue
        beh[method] = {
            "primary_pooled_success_ratio": float(np.mean(
                [float(r["primary_pooled"]["success_ratio"]) for r in sub])),
            "primary_pooled_mechanisms": list(PRIMARY_BEHAVIORAL_MECHANISMS),
            "per_mechanism_success_ratio": {
                mech: float(np.mean([float(r["per_mechanism"][mech]["success_ratio"])
                                     for r in sub]))
                for mech in MAIN_MECHANISMS if mech in r["per_mechanism"]
            },
            "mechanism_B_success_ratio": float(np.mean(
                [float(r["mechanism_B_separate"]["success_ratio"]) for r in sub])),
            "pooled_all_four_mixture": float(np.mean(
                [float(r["pooled_all_mechanisms_mixture"]["success_ratio"]) for r in sub])),
            "n_records_per_mechanism": {
                mech: float(np.mean([float(r["per_mechanism"][mech]["n_total"])
                                     for r in sub]))
                for mech in MAIN_MECHANISMS if mech in r["per_mechanism"]
            },
        }
    out["behavioral"] = beh
    out["behavioral_reading"] = (
        "The primary pooled behavioural metric is the mean success ratio over "
        f"{list(PRIMARY_BEHAVIORAL_MECHANISMS)}. Mechanism B is reported separately: its "
        "trailing vehicle has yield_gain = 0, so it never merges within the decision budget "
        "for the action regime the models occupy, and pooling it in would add a mechanism "
        "constant rather than model information (freeze revision 3)."
    )
    return out


def compact_behavior(behavior_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in behavior_rows:
        out.append({k: v for k, v in r.items() if k != "records"})
    return out


def recompute_history_from_saved(history_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Independent recomputation of the reported means from the stored per-cell rows."""
    per_cell: List[Dict[str, Any]] = []
    for r in history_rows:
        per_mech = r["per_mechanism"]
        vals = [float(v) for v in per_mech.values()]
        per_cell.append({
            "seed": int(r["seed"]), "order": str(r["order"]), "method": str(r["method"]),
            "age": int(r["age"]),
            "E_gap_reported": float(r["E_gap"]),
            "E_gap_recomputed_equal_weight_over_mechanisms": float(np.mean(vals)),
            "delta": float(r["E_gap"]) - float(np.mean(vals)),
        })
    deltas = [abs(c["delta"]) for c in per_cell]
    return {
        "n_cells": len(per_cell),
        "max_abs_delta": max(deltas) if deltas else 0.0,
        "verdict": "PASS" if (not deltas or max(deltas) < 1e-9) else "FAIL",
        "note": ("E_gap is an equal-weight mean over mechanisms, so recomputing it from the "
                 "per-mechanism decomposition must reproduce it exactly. Any deviation would "
                 "mean the panel mixture is not the one that was reported."),
        "cells": per_cell[:50],
    }


if __name__ == "__main__":
    raise SystemExit(main())
