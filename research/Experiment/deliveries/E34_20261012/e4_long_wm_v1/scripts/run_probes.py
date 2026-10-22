"""E4 探针运行入口（**开发规模**；正式运行在 20-block 主链结束后批量执行）。

流程
----
1. 共同 M0（A 数据预训练，默认开发规模）；M0 不执行 CBP。
2. 各更新方法从同一 M0 分叉，读取同一外生流；在指定 block 边界保存检查点（age=k）。
3. 对每个检查点执行三种探针：
   - `standard`：fresh optimizer、常数 lr、禁用主 replay/DualMemory/CBP、相同 probe_adapt
     数据顺序、batch=32、相同 U 次更新；评分点默认 u=0/50/100/250/500。
   - `carryopt`：仅 R/C、age∈{0,20}；复制主 optimizer moment/step，lr 置常数。
   - `fresh_weight`：同架构随机初始化，每 seed/probe 只训练一次，跨年龄复用。
4. 输出探针记录 JSONL 与 AULC 行、D_m、ΔP。

**本脚本不运行正式 20-block 矩阵，也不冻结协议。**
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from src import regimes  # noqa: E402
from src.evaluate import (PROBE_UPDATE_POINTS, build_prediction_panel, delta_P_by_pair,
                          evaluate_prediction_panel, panel_hash)  # noqa: E402
from src.probe_runner import (ProbeRecord, ProbeRunner, ProbeSpec, aulc_rows, curve_from_records,
                              delta_P_rows)  # noqa: E402
from src.replay import Segment  # noqa: E402
from src.rssm import ModelConfig  # noqa: E402
from src.stream import CausalStream, TRANSITIONS_PER_BLOCK, sequence_for  # noqa: E402
from src.sumo_env import make_env  # noqa: E402
from src.train import (METHODS, UPDATING_METHODS, fork_runners, pretrain_m0,  # noqa: E402
                       run_chain_order)


def build_probe_env_factory(backend: str):
    def factory(regime: str):
        return make_env(backend, regime=regime)
    return factory


def run_dev_matrix(args) -> dict:
    t0 = time.time()
    m0_model, m0_segs, m0_audit = pretrain_m0(
        backend=args.backend, seed=args.seed, transitions=args.m0_transitions,
        updates=args.m0_updates, model_cfg=ModelConfig.small(), batch_segments=args.probe_batch)
    runners = fork_runners(m0_model, m0_segs, seed=args.seed,
                           methods=tuple(UPDATING_METHODS))
    snapshots: Dict[int, Dict[str, dict]] = {0: {m: _snapshot(r) for m, r in runners.items()}}
    schedule = sequence_for(args.order)[: args.chain_blocks]
    env = make_env(args.backend, regime=schedule[0])
    stream = CausalStream(env, schedule, transitions_per_block=args.chain_transitions,
                          updates_trigger_every=args.updates_trigger, seed=args.seed)
    per_block: Dict[int, dict] = {}
    block_seen = 0
    for it in stream:
        if it.packet is None:
            continue
        for m, r in runners.items():
            r.run_packet(it.packet, n_updates=args.updates_per_trigger)
        it.packet.expire()
        if it.transition.block_index != block_seen:
            block_seen = it.transition.block_index
            snapshots[block_seen] = {m: _snapshot(r) for m, r in runners.items()}
    snapshots[len(schedule)] = {m: _snapshot(r) for m, r in runners.items()}
    env.close()

    # 固定 probe_eval 面板（发展规模；正式为每机制 200 episode）
    env_factory = build_probe_env_factory(args.backend)
    panel = build_prediction_panel(env_factory, regimes.MAIN_REGIME_IDS, args.panel_episodes,
                                   seed=args.seed + 7, stride=15, horizon=15)
    phash = panel_hash(panel, extra={"backend": args.backend, "n": len(panel)})

    def eval_fn(model):
        return float(evaluate_prediction_panel(model, panel, args.n_particles)["E_gap"])

    # probe_adapt：协议 §9.3 要求每个 seed/probe 独立的 10,000 真实转移，且不得来自
    # 主经验流。原先复用 M0 段落既不独立、机制也不是 probe 机制；此处改为在 probe
    # 机制下用专用 RNG 流真实采集（种子由 (seed, probe_id) 派生，与主流不可能碰撞）。
    if args.adapt_source == "independent":
        from src.probe_data import collect_segments
        adapt, adapt_audit = collect_segments(
            args.probe_id, seed=args.seed,
            n_transitions=args.adapt_transitions, backend=args.backend)
        print(f"[probe_adapt] independent collection: segments={adapt_audit['n_segments']} "
              f"valid={adapt_audit['collected_valid_transitions']} "
              f"episodes={adapt_audit['n_episodes']} "
              f"hash={adapt_audit['segments_hash'][:16]}")
        # independence guard against the main stream's first-packet content
        main_keys = {s.content_key() for s in m0_segs}
        overlap = main_keys & {s.content_key() for s in adapt}
        if overlap:
            raise SystemExit(f"probe_adapt overlaps the M0/main stream on "
                             f"{len(overlap)} segments; refusing to run")
        print("[probe_adapt] disjoint from main-stream M0 segments: OK")
    else:
        adapt = list(m0_segs)
        adapt_audit = {"source": "m0_reuse_DEVELOPMENT_SHORTCUT",
                       "warning": "probe_adapt is NOT independent; protocol §9.3 violated"}
        print("[probe_adapt] WARNING using M0 segments (development shortcut)")
    spec = ProbeSpec(probe_id=args.probe_id, ages=tuple(snapshots),
                     update_points=tuple(args.probe_updates), U=max(args.probe_updates),
                     batch_segments=args.probe_batch, seed=args.seed, n_particles=args.n_particles)
    runner = ProbeRunner(spec, eval_fn=eval_fn)

    records: List[dict] = []
    entries: List[Tuple[dict, Sequence[ProbeRecord]]] = []
    ages = sorted(snapshots)
    ages = [a for a in ages if a in (0, len(schedule))]
    for age in ages:
        for method, snap in snapshots[age].items():
            recs = runner.run_standard(
                main_state_dict=snap["state_dict"], adapt=adapt, panel=panel,
                main_state_hash_fn=snap["hash_fn"], main_checkpoint_hash=snap["hash"],
                age=age, probe_id=args.probe_id)
            records.extend(r.to_dict() for r in recs)
            entries.append(({"seed": args.seed, "order": args.order, "probe": args.probe_id,
                             "method": method, "age": age}, recs))
            if args.carryopt and method in ("Reservoir", "ReservoirCBPInspired") \
                    and age in (0, len(schedule)):
                crecs = runner.run_carryopt(
                    main_state_dict=snap["state_dict"],
                    main_optimizer_state=snap["optimizer_state"], adapt=adapt, panel=panel,
                    main_state_hash_fn=snap["hash_fn"], main_checkpoint_hash=snap["hash"],
                    age=age, probe_id=args.probe_id)
                records.extend(r.to_dict() for r in crecs)
                entries.append(({"seed": args.seed, "order": args.order,
                                 "probe": args.probe_id, "method": method + "|carryopt",
                                 "age": age}, crecs))
    fw = runner.run_fresh_weight(arch_state_dict=snapshots[0]["Reservoir"]["state_dict"],
                                 adapt=adapt, panel=panel, probe_id=args.probe_id)
    records.extend(r.to_dict() for r in fw)
    entries.append(({"seed": args.seed, "order": args.order, "probe": args.probe_id,
                     "method": "FreshWeight", "age": ages[-1]}, fw))

    rows = aulc_rows(entries, spec.update_points, spec.U)
    # ΔP 只在主对比的两个方法之间计算；FreshWeight 与 carryopt 单列，不参与配对
    pair_rows = [r for r in rows if r["method"] in ("Reservoir", "ReservoirCBPInspired")
                 and r["age"] in (ages[0], ages[-1])]
    dp = (delta_P_rows(pair_rows, age=ages[-1], baseline_age=ages[0])
          if len({r["method"] for r in pair_rows}) >= 2 else {})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    summary = {
        "scale": "DEVELOPMENT_ONLY",
        "backend": args.backend, "seed": args.seed, "order": args.order,
        "probe_id": args.probe_id, "panel_hash": phash, "panel_size": len(panel),
        "update_points": list(spec.update_points), "U": spec.U,
        "m0_audit": m0_audit, "snapshot_ages": ages,
        "probe_adapt_audit": adapt_audit,
        "rows": rows,
        "delta_P_by_pair": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in dp.items()},
        "wall_seconds": round(time.time() - t0, 2),
        "note": "开发规模，不是正式探针矩阵，也不用于冻结协议。",
    }
    (out_dir / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _snapshot(runner) -> dict:
    """复制权重/规范化/optimizer（**不复制主 buffer**）并对当前主状态取 hash。"""
    state = {k: v.detach().clone() for k, v in runner.model.state_dict().items()}
    return {
        "state_dict": state,
        "optimizer_state": copy.deepcopy(runner.optimizer.state_dict()),
        "hash": runner.state_hash(),
        "hash_fn": runner.state_hash,
        "method": runner.method,
    }


def main() -> dict:
    ap = argparse.ArgumentParser(description="E4 探针（开发规模）")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--seed", type=int, default=81101)
    ap.add_argument("--order", default="O1")
    ap.add_argument("--probe-id", default="P1")
    ap.add_argument("--m0-transitions", type=int, default=1200)
    ap.add_argument("--m0-updates", type=int, default=60)
    ap.add_argument("--chain-blocks", type=int, default=2)
    ap.add_argument("--chain-transitions", type=int, default=300)
    ap.add_argument("--updates-trigger", type=int, default=100)
    ap.add_argument("--updates-per-trigger", type=int, default=4)
    ap.add_argument("--probe-batch", type=int, default=8)
    ap.add_argument("--probe-updates", type=int, nargs="+", default=[0, 10, 30])
    ap.add_argument("--adapt-source", default="independent",
                    choices=["independent", "m0"],
                    help="independent = protocol 9.3 compliant probe_adapt collection; "
                         "m0 = legacy development shortcut (violates 9.3, recorded)")
    ap.add_argument("--adapt-transitions", type=int, default=10000,
                    help="protocol 9.3 default is 10,000 real transitions per seed/probe")
    ap.add_argument("--n-particles", type=int, default=2)
    ap.add_argument("--panel-episodes", type=int, default=2)
    ap.add_argument("--carryopt", action="store_true", default=True)
    ap.add_argument("--out-dir", default=str(EXT_ROOT / "runs" / "dev_probes"))
    args = ap.parse_args()
    summary = run_dev_matrix(args)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "m0_audit")},
                     ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    mp.freeze_support()
    main()
