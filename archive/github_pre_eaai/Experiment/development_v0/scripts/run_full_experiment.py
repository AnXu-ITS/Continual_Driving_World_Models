"""多种子 × 多顺序的演示规模主比较（§7–§8），生成论文用图。

运行：python scripts/run_full_experiment.py [--seeds 3] [--orders ABA,BAB]
输出：
- results/experiment_results.json  全部原始结果
- results/fig_audit_matrix.png     版本×情境审计矩阵（E/S，按种子平均）
- results/fig_main_comparison.png  主比较：旧情境保留率（按臂，含种子误差）
- results/fig_ranking_diagnostic.png 候选排序诊断 R_k 分布

说明：本脚本跑 toy 环境演示规模（起始开发参数），正式实验须换 SUMO 场景并冻结参数。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# 小模型 + 短序列在 CPU 上单线程更快（避免多线程调度开销），并抑制线程争用带来的抖动。
torch.set_num_threads(1)

# 项目根（Experiment/）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                    # noqa: E402
from src.env.toy_env import OBS_DIM, ACT_DIM, I_INTENT, collection_policy  # noqa: E402
from src.model.world_model import WorldModel                      # noqa: E402
from src.model.planner import Planner                             # noqa: E402
from src.training.trainer import collect_phase, train_arm, ARMS   # noqa: E402
from src.eval.audit_matrix import compute_audit, forgetting_drop  # noqa: E402
from src.eval.ranking_diagnostic import ranking_diagnostic        # noqa: E402


def collect_decision_states(env, order, cfg, seed, n_states=20):
    """从留出决策状态取样：intent>0.5 的观测（测试侧，不用于训练）。

    用固定采集策略（与训练流同源、独立于学习型 WM）逼近前车使 intent 触发，
    捕获该决策点观测作为排序诊断输入。
    """
    rng = np.random.default_rng(seed + 999)
    states = []
    for r in order:
        n = 0
        while len(states) < n_states and n < 400:
            obs = env.reset(r)
            for _ in range(env.max_steps):
                if obs[I_INTENT] > 0.5:
                    states.append((obs.copy(), r))
                    break
                a = collection_policy(obs, rng)
                obs, done, _ = env.step(a)
                if done:
                    break
            n += 1
    return states[:n_states]


def run_one(env, planner, stream, order, arm, cfg, seed, decision_states):
    # 关键：先固定 torch RNG 再初始化模型，保证四臂从相同权重出发（否则每臂随机初始化
    # 不同，在少量更新/临界并线下会让 S 在 0↔1 之间翻转，破坏可比性）。
    torch.manual_seed(seed)
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    checkpoints = train_arm(arm, model, stream, cfg, seed)
    aud = compute_audit(checkpoints, order, model, planner, env, cfg, seed)
    # 用最终 checkpoint 做排序诊断
    model.load_state_dict(checkpoints[-1])
    model.eval()
    diag = ranking_diagnostic(model, planner, env, decision_states, cfg)
    return {
        "E": aud.E.tolist(),
        "S": aud.S.tolist(),
        "S_violation": aud.S_violation.tolist(),
        "S_timeout": aud.S_timeout.tolist(),
        "mean_R": diag["mean_R"],
        "pct_zero_R": diag["pct_zero_R"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--orders", type=str, default="ABA,BAB")
    ap.add_argument("--env", choices=["toy", "sumo"], default="toy")
    args = ap.parse_args()
    seeds = list(range(args.seeds))
    orders = [o.strip() for o in args.orders.split(",")]

    cfg = Config.from_yaml(ROOT / "config" / "default.yaml")
    if args.env == "sumo":
        from src.env.sumo_scenario import SumoRampMerge
        env = SumoRampMerge.from_defaults("A")
        # SUMO 每步经 TraCI（慢），用更小演示规模；正式规模见 default.yaml
        cfg.model.hidden = 48
        cfg.training.updates_per_phase = 120
        cfg.eval.steps_per_phase = 300
        cfg.eval.n_test_episodes_per_regime = 8
        cfg.eval.audit_repeats_per_candidate = 1
    else:
        from src.env.toy_env import RampMergeEnv
        env = RampMergeEnv(max_steps=100)
        # 演示规模（起始开发参数；正式实验用 default.yaml 的 2000 updates）
        cfg.model.hidden = 48
        cfg.training.updates_per_phase = 120
        cfg.eval.steps_per_phase = 500
        cfg.eval.n_test_episodes_per_regime = 12

    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)

    results = {}
    for seed in seeds:
        results[str(seed)] = {}
        for order in orders:
            print(f"[seed {seed}] order {order}: collecting stream...", flush=True)
            rng = np.random.default_rng(seed)
            stream = [collect_phase(env, r, cfg.eval.steps_per_phase, rng) for r in order]
            decision_states = collect_decision_states(env, order, cfg, seed,
                                                      n_states=8 if args.env == "sumo" else 20)
            results[str(seed)][order] = {}
            for arm in ARMS:
                print(f"  arm={arm} ...", flush=True)
                results[str(seed)][order][arm] = run_one(
                    env, planner, stream, order, arm, cfg, seed, decision_states)

    (ROOT / "results").mkdir(exist_ok=True)
    res_name = ("experiment_results.json" if args.env == "toy"
                else f"experiment_results_{args.env}.json")
    out_json = ROOT / "results" / res_name
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_json)
    return results


if __name__ == "__main__":
    main()
