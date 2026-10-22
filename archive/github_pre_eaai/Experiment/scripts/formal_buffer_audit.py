"""正式容量 + 阶段长度应用到开发数据流 → 到主时点(k_main=1)的 buffer/replay 账本（§5）。

不跑全部正式训练：只收集 phase0(A)、phase1(B) 两段正式交互长度的开发流，按真实 episode
切片与实际 dtype 送入 FIFO / Reservoir（正式 capacity_bytes=1_000_000），读出账本，
并模拟 phase1 训练中的回放抽样来源分布与内容分化时点。

输出：results/formal_buffer_audit.jsonl（每条 = 一个 arm × 阶段 的账本记录）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                     # noqa: E402
from src.env.toy_env import RampMergeEnv                           # noqa: E402
from src.model.buffer import make_buffer, _PER_SEG_OVERHEAD        # noqa: E402
from src.training.trainer import collect_phase                     # noqa: E402

BUDGET_DEFINITION = "payload_bytes（仅 segment obs+act 数组字节；元数据/对象开销另计 _PER_SEG_OVERHEAD 估算）"


def main():
    cfg = Config.from_yaml(ROOT / "config" / "default.yaml")  # 正式容量 1_000_000、steps_per_phase=20000
    seed = 0
    rng = np.random.default_rng(seed)
    env = RampMergeEnv(max_steps=cfg.env.max_episode_steps)

    order = ["A", "B"]
    stream = [collect_phase(env, r, cfg.eval.steps_per_phase, rng, cfg.env.max_episode_steps)
              for r in order]

    n_rep = int(round(cfg.training.batch_size * cfg.training.current_replay_ratio
                      / (1.0 + cfg.training.current_replay_ratio)))
    records = []
    arm_buffers = {}
    for arm in ("fifo", "reservoir"):
        buf = make_buffer(arm, cfg.buffers.capacity_bytes, seed=seed)
        arm_buffers[arm] = buf
        for phase_idx, segs in enumerate(stream):
            for s in segs:
                buf.add(s, phase=order[phase_idx])
            a = buf.audit()
            seg_bytes = segs[0].nbytes() if segs else 0
            records.append({
                "arm": arm, "phase": phase_idx, "regime": order[phase_idx],
                "capacity_bytes": a.capacity_bytes,
                "budget_definition": BUDGET_DEFINITION,
                "segment_payload_bytes": seg_bytes,
                "metadata_and_overhead_bytes": a.buffer_total_estimate_bytes - a.buffer_payload_bytes,
                "unique_segments_seen": a.unique_segments_seen,
                "inserted_segments": a.inserted_segments,
                "buffer_slots": a.buffer_slots,
                "buffer_payload_bytes": a.buffer_payload_bytes,
                "buffer_total_estimate_bytes": a.buffer_total_estimate_bytes,
                "evictions": a.evictions,
                "replacements": a.replacements,
                "admissions_rejected": a.admissions_rejected,
                "first_eviction_position": a.first_eviction_at,
                "first_replacement_position": a.first_replacement_at,
                "retained_source_counts": a.source_phase_distribution,
                "retained_age_distribution": a.segment_age_distribution,
                "content_hash": a.buffer_content_hash,
                "constraint_active": (a.evictions + a.replacements) > 0,
            })

    # 内容分化时点（训练前）与回放抽样来源分布（模拟 phase1 训练中的回放抽样）
    fifo, res = arm_buffers["fifo"], arm_buffers["reservoir"]
    diverged_before_training = fifo.audit().buffer_content_hash != res.audit().buffer_content_hash
    for arm, buf in (("fifo", fifo), ("reservoir", res)):
        arm_rng = np.random.default_rng(seed + (0 if arm == "fifo" else 1))
        for _ in range(cfg.training.updates_per_phase):
            buf.sample(n_rep, arm_rng)
        records.append({
            "arm": arm, "phase": "replay_simulation",
            "note": "phase1 训练回放抽样来源分布（replay-only 模拟；当前批抽样未计入）",
            "replay_draw_source_counts": buf.audit().replay_draw_source_counts,
            "replay_updates": cfg.training.updates_per_phase,
            "n_replay_per_update": n_rep,
        })
    records.append({
        "arm": "cross", "phase": "divergence",
        "diverged_before_training": diverged_before_training,
        "note": "FIFO 与 reservoir 内容 hash 在 phase1 训练前是否已分化",
    })

    out = ROOT / "results" / "formal_buffer_audit.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved {out} ({len(records)} records)")
    for rec in records:
        if rec.get("phase") in (0, 1):
            print(f"  {rec['arm']} phase{rec['phase']}: slots={rec['buffer_slots']} "
                  f"payload={rec['buffer_payload_bytes']} evict={rec['evictions']} "
                  f"repl={rec['replacements']} first_evict={rec['first_eviction_position']} "
                  f"first_repl={rec['first_replacement_position']} src={rec['retained_source_counts']}")
    print(f"  diverged_before_training = {diverged_before_training}")


if __name__ == "__main__":
    main()
