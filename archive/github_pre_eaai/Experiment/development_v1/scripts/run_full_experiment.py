"""多种子 × 多顺序的主比较（§7–§8），生成论文用图。

运行：
  python scripts/run_full_experiment.py --env toy --seeds 3 --orders ABA,BAB      # 开发/演示规模
  python scripts/run_full_experiment.py --env toy --formal                        # 正式：读冻结配置，拒绝 demo 覆盖

输出（results/）：
- experiment_results{,_sumo}.json   全部原始结果（含 E/E_free/S/分项、缓冲审计、排序诊断）
- fig_*                              论文用图

协议修复要点：
- 共同预训练 M0 一次，复制权重/优化器后四臂分叉（记录 M0 hash）。
- 主比较检查点 = 第 1 阶段学完（k=1），排序诊断在同一检查点、同一旧情境、完整候选上执行。
- 正式模式读取 config/frozen.json；遇 demo 覆盖立即报错，不静默降级。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                    # noqa: E402
from src.env.toy_env import OBS_DIM, ACT_DIM                       # noqa: E402
from src.model.world_model import WorldModel                       # noqa: E402
from src.model.planner import Planner                              # noqa: E402
from src.training.trainer import collect_phase, pretrain_m0, train_arm, ARMS  # noqa: E402
from src.eval.audit_matrix import compute_audit                    # noqa: E402
from src.eval.ranking_diagnostic import ranking_diagnostic, collect_decision_points  # noqa: E402


def state_dict_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(sd[k].cpu().numpy()).tobytes())
    return h.hexdigest()


def make_env(env_kind: str, cfg: Config):
    if env_kind == "sumo":
        from src.env.sumo_scenario import SumoRampMerge
        return SumoRampMerge.from_defaults("A")
    from src.env.toy_env import RampMergeEnv
    return RampMergeEnv(max_steps=cfg.env.max_episode_steps)


def run_order(env, planner, order, cfg, seed, env_kind, n_decision_states):
    rng = np.random.default_rng(seed)
    stream = [collect_phase(env, r, cfg.eval.steps_per_phase, rng, cfg.env.max_episode_steps)
              for r in order]

    # 共同预训练 M0 一次（四臂从同一权重/优化器分叉）
    torch.manual_seed(seed)
    m0 = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    pretrained = pretrain_m0(m0, stream[0], cfg, seed)
    m0_hash = state_dict_hash(pretrained["model"])

    # 主比较时点在旧情境（order[0]）上，且用同一检查点做排序诊断
    old_regime = order[0]
    k_main = 1 if len(order) >= 2 else 0
    decision_points = collect_decision_points(env, old_regime, cfg, seed, n_states=n_decision_states)

    arm_results = {}
    for arm in ARMS:
        model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
        checkpoints, buffer_audits = train_arm(arm, model, stream, cfg, seed,
                                               pretrained=pretrained, phase_labels=order)
        aud = compute_audit(checkpoints, order, model, planner, env, cfg, seed)

        model.load_state_dict(checkpoints[k_main])
        model.eval()
        diag = ranking_diagnostic(model, planner, env, decision_points, cfg)

        arm_results[arm] = {
            "E": aud.E.tolist(),
            "E_free": aud.E_free.tolist(),
            "S": aud.S.tolist(),
            "S_violation": aud.S_violation.tolist(),
            "S_timeout": aud.S_timeout.tolist(),
            "checkpoint_hashes": [state_dict_hash(ck) for ck in checkpoints],
            "buffer_audits": [b.to_dict() if b is not None else None for b in buffer_audits],
            "mean_R": diag["mean_R"],
            "pct_zero_R": diag["pct_zero_R"],
            "u_hat": diag["u_hat"],
        }
    return {"m0_hash": m0_hash, "k_main": k_main, "old_regime": old_regime,
            "arms": arm_results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["toy", "sumo"], required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--orders", type=str, default="ABA,BAB")
    ap.add_argument("--formal", action="store_true",
                    help="读取 config/frozen.json 正式运行；拒绝任何 demo 覆盖")
    args = ap.parse_args()
    seeds = list(range(args.seeds))
    orders = [o.strip() for o in args.orders.split(",")]

    if args.formal:
        frozen = ROOT / "config" / "frozen.json"
        if not frozen.exists():
            raise SystemExit("正式模式需要 config/frozen.json（先冻结配置）")
        cfg = Config.from_json(frozen)
        print(f"[formal] resolved config from {frozen}")
    else:
        cfg = Config.from_yaml(ROOT / "config" / "default.yaml")
        # 开发/演示规模（明确标注；非正式结果）
        if args.env == "sumo":
            cfg.model.hidden = 48
            cfg.training.updates_per_phase = 120
            cfg.eval.steps_per_phase = 300
            cfg.eval.n_test_episodes_per_regime = 8
            cfg.eval.audit_repeats_per_candidate = 1
        else:
            cfg.model.hidden = 32
            cfg.training.updates_per_phase = 60
            cfg.eval.steps_per_phase = 400
            cfg.eval.n_test_episodes_per_regime = 8
            cfg.eval.audit_repeats_per_candidate = 3
            # 开发规模字节预算：确保主比较时点前真实发生淘汰/替换（机制验证用，非正式冻结预算）
            cfg.buffers.capacity_bytes = 30_000
        print(f"[dev] demo-scale overrides applied (NOT formal): hidden={cfg.model.hidden}, "
              f"updates={cfg.training.updates_per_phase}, steps={cfg.eval.steps_per_phase}")

    env = make_env(args.env, cfg)
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)

    n_decision_states = 6 if args.env == "sumo" else 15

    results = {"config": _resolved_cfg(cfg), "orders": orders, "seeds": {}}
    for seed in seeds:
        results["seeds"][str(seed)] = {}
        for order in orders:
            print(f"[seed {seed}] order {order} ...", flush=True)
            results["seeds"][str(seed)][order] = run_order(
                env, planner, order, cfg, seed, args.env, n_decision_states)

    (ROOT / "results").mkdir(exist_ok=True)
    out_name = "experiment_results.json" if args.env == "toy" else "experiment_results_sumo.json"
    out_json = ROOT / "results" / out_name
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_json)
    return results


def _resolved_cfg(cfg: Config) -> dict:
    from dataclasses import asdict
    return asdict(cfg)


if __name__ == "__main__":
    main()
