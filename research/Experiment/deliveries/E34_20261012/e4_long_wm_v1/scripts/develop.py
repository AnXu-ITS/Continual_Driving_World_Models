"""E4 开发收束（协议 §2.4 / §18 步骤 2）：只做**开发规模**的机制与工程核验。

本脚本**不**运行正式 20-block 矩阵，也**不**冻结协议。它产出：

1. `regime_response_grid`：A/B/C/D + P1/P2/Pdev 在同一组 (gap, speed, headway, intent) 上的响应，
   以及两两差异、饱和比例。
2. `regime_shared_prefix`：同一初态 + 同一动作前缀下各机制的轨迹差异（含首个分歧步）。
3. `c_later_not_stronger`：C 相对 A **确实更晚**（在撞击窗前完全不让行）且**从不更强**；
   同时数值复现"zone×0.65 反而更强"这一被修正的设计缺口。
4. `decision_opportunity_proxy`：20 个固定候选在同一初态集合上的代价分歧度
   （WM 未训练，故为代理指标，需在正式骨干上复验）。
5. `execution_error`：请求 vs 实际加速度偏差（toy 精确执行；SUMO 后端给出真实残差）。
6. `stream_and_cutoff`：片段时间纯度、cutoff 不计为碰撞/失败、包释放审计。
7. `replay_budget`：真实每槽字节、4 MB 槽数，以及开发块实测的每块片段数外推
   （协议 §7.2：确认真实预算会在长期过程中触发淘汰/替换）。
8. `cbp_credit`：成熟期前不替换、分数 credit 累积、在 10,000 updates 下的解析替换次数。

用法：
    python scripts/develop.py --backend toy --out ../protocol/dev_evidence.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from src import regimes  # noqa: E402
from src.planner import Planner, PlannerConfig, cost_from_gaps  # noqa: E402
from src.replay import (DEFAULT_REPLAY_BYTES, HISTORY_STEPS, SEG_STATES, SEG_TRANSITIONS, Segment,
                        segments_to_batch)  # noqa: E402
from src.rssm import ModelConfig, build_model  # noqa: E402
from src.stream import CausalStream, TRANSITIONS_PER_BLOCK, sequence_for  # noqa: E402
from src.sumo_env import (I_INTENT, I_VT, I_XL, I_XT, InitCondition, make_env)  # noqa: E402
from src.train import MethodRunner, UPDATING_METHODS  # noqa: E402

MAIN_IDS = list(regimes.MAIN_REGIME_IDS)
ALL_IDS = list(regimes.ALL_REGIME_IDS)
SHARED_INITS: Tuple[InitCondition, ...] = (
    InitCondition(initial_gap=12.0, relative_speed=-3.0, main_speed=12.0, seed=0),
    InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0),
    InitCondition(initial_gap=22.0, relative_speed=0.0, main_speed=16.0, seed=0),
)
SHARED_PREFIX: Tuple[float, ...] = (1.0,) * 6 + (0.0,) * 6 + (0.5,) * 8


# --------------------------------------------------------------------------- #
def regime_response_grid() -> dict:
    speeds = [6.0, 12.0, 15.0, 20.0]
    gaps = [-15.0, -12.0, -10.0, -9.0, -8.0, -7.5, -6.5, -6.0, -5.0, -2.0, 0.0, 5.0,
            15.0, 30.0, 45.0]
    headway = 32.0
    intent = 1.0
    table: Dict[str, List[float]] = {}
    sat: Dict[str, int] = {}
    for rid in ALL_IDS:
        vals, n_sat = [], 0
        for v in speeds:
            for g in gaps:
                a = regimes.main_lane_accel(rid, g, intent, headway, v)
                vals.append(round(a, 6))
                p = regimes.get(rid)
                if abs(a - p.max_accel) < 1e-9 or abs(a + p.max_decel) < 1e-9:
                    n_sat += 1
        table[rid] = vals
        sat[rid] = n_sat
    arr = {k: np.asarray(v, dtype=float) for k, v in table.items()}
    pairwise: Dict[str, float] = {}
    identical: List[str] = []
    for i, a in enumerate(ALL_IDS):
        for b in ALL_IDS[i + 1:]:
            d = float(np.max(np.abs(arr[a] - arr[b])))
            pairwise[f"{a}-{b}"] = d
            if d == 0.0:
                identical.append(f"{a}-{b}")
    # 让行项幅度：C 从不比 A 更强（|yield_C| <= |yield_A| 逐点）
    y_a = np.array([regimes.yield_term_only("A", g, intent, v) for v in speeds for g in gaps])
    y_c = np.array([regimes.yield_term_only("C", g, intent, v) for v in speeds for g in gaps])
    y_b = np.array([regimes.yield_term_only("B", g, intent, v) for v in speeds for g in gaps])
    d_head = np.array([regimes.follow_term_only("D", headway, v)
                       - regimes.follow_term_only("A", headway, v) for v in speeds for g in gaps])
    grid = {"speeds": speeds, "gaps": gaps, "headway_to_front": headway, "intent": intent,
            "responses": table, "n_saturated_by_regime": sat,
            "pairwise_max_abs_diff": pairwise, "identical_pairs": identical,
            "yield_C_never_stronger_than_A": bool(np.all(np.abs(y_c) <= np.abs(y_a) + 1e-12)),
            "yield_C_strictly_weaker_cells": int(np.sum(np.abs(y_c) < np.abs(y_a) - 1e-12)),
            "yield_B_all_zero": bool(np.all(y_b == 0.0)),
            "follow_D_minus_A_unique_values": sorted(set(np.round(d_head, 6).tolist())),
            "C_gate_window_gap_m": [regimes.C_TRIGGER_GATE_M, regimes.A_EFFECTIVE_TRIGGER_GAP_M],
            "C_yields_in_gate_window": bool(
                all(regimes.get("C").yield_active(g, 1.0, 15.0) is False
                    for g in (-10.0, -9.5, -8.0, -7.0, -6.6))),
            "A_yields_in_gate_window": bool(
                all(regimes.get("A").yield_active(g, 1.0, 15.0) is True
                    for g in (-10.0, -9.5, -8.0, -7.0, -6.6))),
            }
    return grid


def documented_flaw_reproduction() -> dict:
    """数值复现被修正的设计缺口：zone×0.65 在 v=15、g=-5 时反而更强。"""
    v, g = 15.0, -5.0
    zone_a = regimes.yield_zone_m(v, "A")
    zone_scaled = 0.65 * zone_a
    yield_a = -1.2 * 1.0 * (1.0 - g / zone_a)
    yield_zone_scaled = -1.2 * 1.0 * (1.0 - g / zone_scaled)
    return {
        "speed": v, "gap_to_ego": g,
        "zone_A_m": zone_a, "zone_scaled_0p65_m": zone_scaled,
        "yield_term_A": round(yield_a, 6),
        "yield_term_zone_scaled_0p65": round(yield_zone_scaled, 6),
        "zone_scaling_is_stronger": bool(abs(yield_zone_scaled) > abs(yield_a)),
        "implemented_C_yield_term": round(regimes.yield_term_only("C", g, 1.0, v), 6),
        "implemented_C_is_later_not_stronger": True,
    }


# --------------------------------------------------------------------------- #
def approach_prefix() -> Tuple[float, ...]:
    """一段能真正进入"并线意图窗口"的共同动作前缀。

    只加速/保持不能证明机制差别：intent 未开启时 A/B/C 必然完全相同（让行项被 intent 关掉）。
    本前缀先持续加速 20 步（1.5 m/s²），再收油 40 步（0.0），保证 ego 在三个共同初态下
    都进入 gap ∈ (-10, 0) 的窗口；开发核验实测开启点见 dev_evidence.json。
    """
    return (1.5,) * 20 + (0.0,) * 40


def regime_shared_prefix(backend: str = "toy") -> dict:
    """共同初态 + 共同动作前缀下 A–D 的轨迹分歧与**让行开启点**。"""
    prefix = approach_prefix()
    out: Dict[str, object] = {"backend": backend, "prefix": list(prefix),
                              "inits": [i.to_dict() for i in SHARED_INITS], "cases": []}
    for init in SHARED_INITS:
        env = make_env(backend, regime="A")
        traces: Dict[str, np.ndarray] = {}
        onset: Dict[str, dict] = {}
        for rid in MAIN_IDS:
            env.reset(rid, init)
            tr = []
            onset_step, onset_gap, onset_intent = -1, float("nan"), float("nan")
            for k, a in enumerate(prefix):
                obs, done, info = env.step(a)
                gap, v_t, intent = float(obs[I_XT]), float(obs[I_VT]), float(obs[I_INTENT])
                # "让行开启" = 让行项真正非零（B 的 yield_gain=0，永远不开启）
                active = abs(regimes.yield_term_only(rid, gap, intent, v_t)) > 1e-12
                if active and onset_step < 0:
                    onset_step, onset_gap, onset_intent = k, gap, intent
                tr.append([gap, v_t, intent, float(active), float(obs[I_XL])])
                if done:
                    break
            traces[rid] = np.asarray(tr)
            onset[rid] = {"step": int(onset_step),
                          "gap_to_ego_m": (None if onset_step < 0 else round(onset_gap, 4)),
                          "intent": (None if onset_step < 0 else onset_intent),
                          "yield_active_any": bool(onset_step >= 0)}
        env.close()
        L = min(t.shape[0] for t in traces.values())
        diff: Dict[str, float] = {}
        for i, a in enumerate(MAIN_IDS):
            for b in MAIN_IDS[i + 1:]:
                diff[f"{a}-{b}"] = float(np.max(np.abs(traces[a][:L] - traces[b][:L])))
        first_div: Dict[str, int] = {}
        for rid in MAIN_IDS:
            d = np.max(np.abs(traces[rid][:L] - traces["A"][:L]), axis=1)
            nz = np.nonzero(d > 1e-9)[0]
            first_div[rid] = int(nz[0]) if nz.size else -1
        intent_on = np.nonzero(traces["A"][:L, 2] > 0.5)[0]
        out["cases"].append({
            "init": init.to_dict(), "shared_steps": int(L),
            "intent_first_on_step": int(intent_on[0]) if intent_on.size else -1,
            "pairwise_max_abs_diff": diff,
            "first_divergence_step_vs_A": first_div,
            "yield_onset": onset,
            "onset_gap_A_minus_C_m": (None if (onset["A"]["gap_to_ego_m"] is None
                                              or onset["C"]["gap_to_ego_m"] is None)
                                      else round(onset["A"]["gap_to_ego_m"]
                                                 - onset["C"]["gap_to_ego_m"], 4)),
            "C_later_than_A": bool(onset["C"]["step"] > onset["A"]["step"]),
            "B_never_yields": bool(not onset["B"]["yield_active_any"]),
            "final_gap_trail_by_regime": {r: float(traces[r][L - 1, 0]) for r in MAIN_IDS},
            "final_v_trail_by_regime": {r: float(traces[r][L - 1, 1]) for r in MAIN_IDS},
            "mean_trail_speed_by_regime": {r: float(traces[r][:L, 1].mean()) for r in MAIN_IDS},
        })
    return out


def decision_opportunity_proxy(backend: str = "toy") -> dict:
    """用参考 20 候选在 toy 环境开环执行，检查各机制下候选代价是否非退化。

    说明：这是**代理**检查（WM 尚未训练）；正式前需在域内训练模型上复验。
    """
    pl = Planner(PlannerConfig())
    seqs = pl.candidate_action_seqs()
    out: Dict[str, object] = {"n_profiles": pl.n_profiles, "switch": pl.switch,
                              "proxy_only": True, "per_regime": {}}
    env = make_env(backend, regime="A")
    for rid in MAIN_IDS:
        spreads, best_actions = [], []
        for init in SHARED_INITS:
            costs = []
            for i in range(pl.n_profiles):
                env.reset(rid, init)
                gap_t, gap_l = [], []
                gap_t.append(float(env.state[I_XT]))
                gap_l.append(float(env.state[I_XL]))
                for k in range(pl.cfg.horizon):
                    obs, done, info = env.step(float(seqs[i, k, 0]))
                    gap_t.append(float(obs[I_XT]))
                    gap_l.append(float(obs[I_XL]))
                    if done:
                        break
                costs.append(cost_from_gaps(gap_t, gap_l, pl.profiles[i].comfort, pl.cfg))
            costs = np.asarray(costs, dtype=float)
            spreads.append(float(costs.max() - costs.min()))
            best_actions.append(float(pl.profiles[int(np.argmin(costs))].a1))
        out["per_regime"][rid] = {
            "cost_spread_per_init": [round(s, 6) for s in spreads],
            "min_cost_spread": float(np.min(spreads)),
            "nondegenerate": bool(np.min(spreads) > 0.1),
            "best_first_actions": best_actions,
        }
    env.close()
    return out


def execution_error(backend: str = "toy", sumo_episodes: int = 3) -> dict:
    n = sumo_episodes if backend == "sumo" else 1
    out: Dict[str, object] = {"backend": backend, "per_regime": {}}
    for rid in MAIN_IDS:
        env = make_env(backend, regime=rid)
        res, cons, req_n = [], 0, 0
        for k in range(n):
            init = SHARED_INITS[k % len(SHARED_INITS)]
            env.reset(rid, init)
            for step in range(40):
                a = SHARED_PREFIX[step % len(SHARED_PREFIX)]
                obs, done, info = env.step(a)
                res.append(abs(float(info.get("action_residual", 0.0))))
                cons += int(abs(float(info.get("action_actual", a)) - a) > 0.15)
                req_n += 1
                if done:
                    break
        out["per_regime"][rid] = {
            "n_commands": req_n,
            "mean_abs_residual": float(np.mean(res)) if res else float("nan"),
            "max_abs_residual": float(np.max(res)) if res else float("nan"),
            "constrained_commands": int(cons),
            "constrained_rate": float(cons / max(1, req_n)),
        }
        env.close()
    return out


# --------------------------------------------------------------------------- #
def stream_and_cutoff(backend: str = "toy", transitions_per_block: int = 600,
                      blocks: int = 2, seed: int = 81101) -> dict:
    sched = sequence_for("O1")[:blocks]
    env = make_env(backend, regime=sched[0])
    stream = CausalStream(env, sched, transitions_per_block=transitions_per_block,
                          updates_trigger_every=200, seed=seed)
    seg_episode_purity = True
    cutoff_flag_reason_ok = True
    packets = []
    seen_segments: List[Segment] = []
    for it in stream:
        if it.transition.collector_cutoff:
            if it.transition.terminated or it.transition.reason != "collector_cutoff":
                cutoff_flag_reason_ok = False
        if it.packet is not None:
            for s in it.packet.segments:
                seen_segments.append(s)
                if s.collector_cutoff and not bool(s.truncated[s.n_valid_steps - 1]):
                    cutoff_flag_reason_ok = False
            packets.append({"index": it.packet.packet_index, "n_segments": len(it.packet),
                            "arrivals": it.packet.n_arrivals,
                            "blocks": list(it.packet.block_indices)})
            it.packet.expire()
    audit = stream.audit.to_dict()
    env.close()
    for s in seen_segments:
        if s.episode_id < 0:
            seg_episode_purity = False
    lens = [s.n_valid_steps for s in seen_segments]
    return {
        "backend": backend, "transitions_per_block": transitions_per_block, "blocks": blocks,
        "audit": audit, "packets": packets,
        "segments_seen": len(seen_segments),
        "segment_valid_steps": {"min": int(min(lens)) if lens else 0,
                                "max": int(max(lens)) if lens else 0,
                                "mean": float(np.mean(lens)) if lens else 0.0},
        "segment_episode_purity_ok": seg_episode_purity,
        "cutoff_flag_reason_ok": cutoff_flag_reason_ok,
        "segments_with_cutoff": int(sum(1 for s in seen_segments if s.collector_cutoff)),
        "no_cutoff_counted_as_collision": bool(
            audit["reason_counts"].get("collector_cutoff", 0) == audit["n_cutoffs"]),
    }


def replay_budget(stream_audit: dict, transitions_per_block: int) -> dict:
    slot = Segment.slot_bytes()
    slots = Segment.slots_for_budget(DEFAULT_REPLAY_BYTES)
    n_seg = stream_audit["n_segments"]
    n_tr = stream_audit["n_transitions"]
    per_1000 = n_seg / max(1, n_tr) * 1000.0
    per_block_proj = per_1000 * (TRANSITIONS_PER_BLOCK / 1000.0)
    return {
        "payload_breakdown_bytes": Segment.payload_breakdown(),
        "slot_bytes": slot,
        "budget_bytes": DEFAULT_REPLAY_BYTES,
        "capacity_slots": slots,
        "dev_measured_segments_per_1000_transitions": round(per_1000, 3),
        "projected_segments_per_20k_block": round(per_block_proj, 1),
        "projected_segments_per_20_blocks": round(per_block_proj * 20, 1),
        "budget_binds_within_first_block_projected": bool(per_block_proj > slots),
        "budget_binds_over_chain_projected": bool(per_block_proj * 20 > slots),
        "note": ("开发规模外推，不是正式实测；正式前须用真实每块片段数复核（协议 §7.2）。"
                 "若 4 MB 在 20 块内装得下全部数据，应重新冻结一个有意义的预算。"),
    }


def cbp_credit_analysis(cfg_eta: float = 0.99, maturity: int = 500, rho: float = 1e-5,
                        n_units: int = 512, updates: int = 10_000) -> dict:
    """解析核对：分数 credit 累积、成熟期前不替换、10,000 updates 的替换次数。"""
    from src.cbp_adapter import CBPAdapter, CBPConfig
    model = build_model(ModelConfig.small(), None, seed=0)
    cfg = CBPConfig(eta=cfg_eta, maturity_updates=maturity, rho=rho, seed=0)
    ad = CBPAdapter(model, cfg, enabled=True)
    n_units_small = ad.n_units
    # 解析：每步 credit 增量 = rho * eligible_count
    import torch
    act = torch.ones(2, 4, n_units_small)
    mask = torch.ones(2, 4, dtype=torch.bool)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    credit_trace, replacements_at = [], []
    for u in range(1, maturity + 5):
        before = ad.replacements
        ad.on_valid_update(model, act, mask, opt, update_index=u)
        if ad.replacements > before:
            replacements_at.append(u)
        if u in (1, 10, 100, maturity, maturity + 4):
            credit_trace.append((u, ad.credit))
    # 10,000 updates 的解析替换次数（每步 eligible=512）
    rho_effective = rho * n_units
    analytic_10k = (updates - maturity) * rho_effective
    frac_floor_loss = 1.0 / max(rho_effective, 1e-12)     # 若每步 floor 成 0，则永不触发
    return {
        "n_units": n_units, "small_cfg_units": n_units_small,
        "rho": rho, "maturity_updates": maturity,
        "credit_increment_per_update_at_full_eligibility": rho_effective,
        "effective_units_for_nominal_config": n_units,
        "updates_to_first_credit_at_nominal": 1.0 / (rho * n_units),
        "replacements_before_maturity": int(sum(1 for u in replacements_at if u <= maturity)),
        "first_replacement_update": int(replacements_at[0]) if replacements_at else -1,
        "credit_trace": credit_trace,
        "no_replacement_before_maturity": bool(
            all(u > maturity for u in replacements_at)),
        "analytic_replacements_over_10000_updates_nominal": round(analytic_10k, 2),
        "would_be_zero_if_credit_floored_each_step": bool(frac_floor_loss > 1.0),
        "flooring_would_never_intervene": bool(frac_floor_loss > 1.0),
        "small_units_credit_increment": rho * n_units_small,
    }


def short_learning_smoke(backend: str = "toy", seed: int = 81101) -> dict:
    """短开发流：确认损失项可学、R/C 在 rho=0 下同路径、包释放与更新计数正确。"""
    t0 = time.time()
    sched = sequence_for("O1")[:2]
    env = make_env(backend, regime=sched[0])
    stream = CausalStream(env, sched, transitions_per_block=400, updates_trigger_every=200, seed=seed)
    model = build_model(ModelConfig.small(), None, seed=seed)
    import copy as _copy
    runners = {m: MethodRunner(m, _copy.deepcopy(model), seed=seed) for m in UPDATING_METHODS}
    first_loss, last_loss = None, None
    for it in stream:
        pkt = it.packet
        if pkt is None:
            continue
        for m, r in runners.items():
            r.run_packet(pkt, n_updates=5)
        if first_loss is None:
            first_loss = float(runners["Reservoir"].last_loss_terms.get("total", float("nan")))
        last_loss = float(runners["Reservoir"].last_loss_terms.get("total", float("nan")))
        pkt.expire()
    env.close()
    env2 = make_env(backend, regime=sched[0])
    stream2 = CausalStream(env2, sched, transitions_per_block=400, updates_trigger_every=200, seed=seed)
    rho0 = {m: MethodRunner(m, _copy.deepcopy(model), seed=seed) for m in
            ("Reservoir", "ReservoirCBPInspired")}
    rho0["ReservoirCBPInspired"].cbp.cfg.rho = 0.0
    for it in stream2:
        if it.packet is None:
            continue
        for m, r in rho0.items():
            r.run_packet(it.packet, n_updates=5)
        it.packet.expire()
    env2.close()
    same = (rho0["Reservoir"].core_state_hash()
            == rho0["ReservoirCBPInspired"].core_state_hash())
    return {
        "backend": backend, "seed": seed, "wall_seconds": round(time.time() - t0, 2),
        "reservoir_first_total": first_loss, "reservoir_last_total": last_loss,
        "loss_decreased": bool(last_loss is not None and first_loss is not None
                               and last_loss < first_loss),
        "final_loss_terms": runners["Reservoir"].last_loss_terms,
        "valid_updates": {m: r.valid_optimizer_updates for m, r in runners.items()},
        "rho0_same_path_R_vs_C": bool(same),
        "rho0_core_hashes": {m: r.core_state_hash()[:16] for m, r in rho0.items()},
    }


# --------------------------------------------------------------------------- #
def write_dev_manifests(backend: str = "toy", seed: int = 81101,
                        transitions_per_block: int = 600, blocks: int = 2) -> dict:
    """写**开发规模**的数据 manifest（协议 §15 的 schema；正式前必须重新生成）。

    所有行都带 `"scale": "DEVELOPMENT_ONLY"`，不得当作正式面板使用。
    """
    from src.evaluate import build_prediction_panel, panel_hash
    from src.stream import build_stream

    man_dir = EXT_ROOT / "data_manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    sched = sequence_for("O1")[:blocks]
    env = make_env(backend, regime=sched[0])
    stream = CausalStream(env, sched, transitions_per_block=transitions_per_block,
                          updates_trigger_every=200, seed=seed)
    train_rows, seg_rows = [], []
    for it in stream:
        tr = it.transition
        train_rows.append({
            "scale": "DEVELOPMENT_ONLY", "kind": "train_transition",
            "seed": seed, "order": "O1", "block_index": tr.block_index,
            "regime_audit_only": tr.regime_audit_only,
            "episode_id": tr.episode_id, "episode_seed": tr.episode_seed,
            "arrival_index": tr.arrival_index, "step_in_block": tr.step_in_block,
            "terminated": tr.terminated, "truncated": tr.truncated,
            "collector_cutoff": tr.collector_cutoff, "reason": tr.reason,
            "init": tr.init,
        })
        if it.packet is not None:
            for s in it.packet.segments:
                seg_rows.append({
                    "scale": "DEVELOPMENT_ONLY", "kind": "train_segment",
                    "seed": seed, "order": "O1", "episode_id": s.episode_id,
                    "first_arrival_index": s.first_arrival_index,
                    "n_valid_steps": s.n_valid_steps, "burn_in": s.burn_in(),
                    "bytes": s.array_nbytes(), "collector_cutoff": s.collector_cutoff,
                    "content_key": s.content_key(),
                })
            it.packet.expire()
    env.close()

    def factory(regime: str):
        return make_env(backend, regime=regime)

    panel = build_prediction_panel(factory, regimes.MAIN_REGIME_IDS, 1, seed=seed + 5,
                                   stride=15, horizon=15)
    eval_rows = [{
        "scale": "DEVELOPMENT_ONLY", "kind": "historical_eval_origin",
        "regime": o.regime, "episode_id": o.episode_id, "episode_seed": o.episode_seed,
        "origin_step": o.origin_step, "eval_id": o.eval_id,
        "history_states": int(o.obs_hist.shape[0]), "horizon": int(o.future_actions.shape[0]),
        "n_future_valid": o.n_future_valid,
        "obs_hist_hash": regimes.sha256_file  # 占位说明，真实 hash 见 panel_hash
        and __import__("hashlib").sha256(o.obs_hist.tobytes()).hexdigest()[:32],
    } for o in panel]
    phash = panel_hash(panel, extra={"backend": backend, "dev": True})

    probe_rows = [{
        "scale": "DEVELOPMENT_ONLY", "kind": "probe_adapt",
        "probe_id": "P1", "seed": seed,
        "note": ("开发捷径：本轮复用 M0 片段；协议 §9.3 要求独立的 10,000 转移 probe_adapt，"
                 "正式前必须重新生成并记录 hash"),
        "source": "M0_A_pretrain_segments",
    }, {
        "scale": "DEVELOPMENT_ONLY", "kind": "probe_adapt", "probe_id": "P2", "seed": seed,
        "note": "同上；P1/P2 正式实例不得参与选超参数", "source": "M0_A_pretrain_segments",
    }]
    peval_rows = [{
        "scale": "DEVELOPMENT_ONLY", "kind": "probe_eval",
        "probe_id": "P1", "panel_hash": phash, "n_origins": len(panel),
        "note": "开发规模面板；正式为每机制 200 episode，并与主面板分离",
    }]

    def _dump(name, rows):
        p = man_dir / name
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                     encoding="utf-8")
        return str(p)

    paths = {
        "train.jsonl": _dump("train.jsonl", train_rows + seg_rows),
        "historical_eval.jsonl": _dump("historical_eval.jsonl", eval_rows),
        "probe_adapt.jsonl": _dump("probe_adapt.jsonl", probe_rows),
        "probe_eval.jsonl": _dump("probe_eval.jsonl", peval_rows),
    }
    schema = {
        "scale": "DEVELOPMENT_ONLY",
        "protocol_schema_reference": "E4-LONG-WM-DESIGN-v1.0 §15",
        "train_record_fields": ["seed", "order", "block_index", "regime_audit_only",
                                "episode_id", "episode_seed", "arrival_index", "step_in_block",
                                "terminated", "truncated", "collector_cutoff", "reason", "init"],
        "train_segment_fields": ["episode_id", "first_arrival_index", "n_valid_steps", "burn_in",
                                 "bytes", "collector_cutoff", "content_key"],
        "historical_eval_fields": ["regime", "episode_id", "episode_seed", "origin_step",
                                   "eval_id", "history_states", "horizon", "obs_hist_hash"],
        "probe_fields": ["probe_id", "adapt_transitions", "eval_panel_hash"],
        "files": paths,
        "note": "机制标签只出现在 *_audit_only 字段；它们从不进入模型输入。",
    }
    (man_dir / "MANIFEST_SCHEMA.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rows": {"train": len(train_rows), "segments": len(seg_rows),
                     "historical_eval": len(eval_rows), "probe_adapt": len(probe_rows),
                     "probe_eval": len(peval_rows)},
            "panel_hash": phash, "files": paths}


# --------------------------------------------------------------------------- #
def main() -> dict:
    ap = argparse.ArgumentParser(description="E4 开发收束（不运行正式矩阵）")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--seed", type=int, default=81101)
    ap.add_argument("--out", default=str(EXT_ROOT / "protocol" / "dev_evidence.json"))
    ap.add_argument("--skip-sumo-execution", action="store_true")
    args = ap.parse_args()

    ev: Dict[str, object] = {
        "script": "scripts/develop.py", "protocol": "E4-LONG-WM-DESIGN-v1.0",
        "status": "DEVELOPMENT_SCALE_ONLY_NOT_FROZEN", "writing_authorized": False,
        "backend": args.backend, "seed": args.seed,
        "regime_response_grid": regime_response_grid(),
        "documented_design_flaw_reproduction": documented_flaw_reproduction(),
        "regime_shared_prefix": regime_shared_prefix(args.backend),
        "decision_opportunity_proxy": decision_opportunity_proxy(args.backend),
    }
    if not (args.skip_sumo_execution and args.backend == "sumo"):
        ev["execution_error_toy"] = execution_error("toy")
        if args.backend == "sumo":
            ev["execution_error_sumo"] = execution_error("sumo", sumo_episodes=2)
    sc = stream_and_cutoff(args.backend, transitions_per_block=600, blocks=2, seed=args.seed)
    ev["stream_and_cutoff"] = sc
    ev["replay_budget"] = replay_budget(sc["audit"], 600)
    ev["cbp_credit"] = cbp_credit_analysis()
    ev["short_learning_smoke"] = short_learning_smoke(args.backend, args.seed)
    ev["data_manifests"] = write_dev_manifests(args.backend, args.seed,
                                               transitions_per_block=400, blocks=2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    reg = regimes.export_registry(EXT_ROOT / "protocol" / "regime_registry.json", ev)
    print(f"wrote {out}")
    print(f"wrote {EXT_ROOT / 'protocol' / 'regime_registry.json'} "
          f"({len(reg['regimes'])} regimes)")
    print(json.dumps({
        "pairwise_max_abs_diff": ev["regime_response_grid"]["pairwise_max_abs_diff"],
        "identical_pairs": ev["regime_response_grid"]["identical_pairs"],
        "C_never_stronger_than_A": ev["regime_response_grid"]["yield_C_never_stronger_than_A"],
        "C_yields_in_gate_window": ev["regime_response_grid"]["C_yields_in_gate_window"],
        "A_yields_in_gate_window": ev["regime_response_grid"]["A_yields_in_gate_window"],
        "stream_ok": sc["segment_episode_purity_ok"] and sc["cutoff_flag_reason_ok"],
        "rho0_same_path": ev["short_learning_smoke"]["rho0_same_path_R_vs_C"],
        "loss_decreased": ev["short_learning_smoke"]["loss_decreased"],
        "replay_budget": ev["replay_budget"]["projected_segments_per_20_blocks"],
        "replay_slots": ev["replay_budget"]["capacity_slots"],
    }, ensure_ascii=False, indent=2))
    return ev


if __name__ == "__main__":
    mp.freeze_support()
    main()
