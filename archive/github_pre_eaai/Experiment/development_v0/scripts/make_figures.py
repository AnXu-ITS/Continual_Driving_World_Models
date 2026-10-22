"""从 experiment_results.json 生成论文用图（§8）。

用法：python scripts/make_figures.py
读取 results/experiment_results.json，输出三张 PNG 到 results/。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["frozen", "sequential", "fifo", "reservoir"]
ARM_LABEL = {"frozen": "Frozen", "sequential": "Sequential", "fifo": "Recent-FIFO",
             "reservoir": "Reservoir-Replay"}
REGIME_ORDER = ["A", "B"]


def load(env="toy"):
    name = "experiment_results.json" if env == "toy" else f"experiment_results_{env}.json"
    p = ROOT / "results" / name
    return json.loads(p.read_text(encoding="utf-8"))


def old_regime(order: list[str]) -> int:
    return 0 if order[0] == "A" else 1   # 列索引：A=0, B=1


def make_figures(env="toy"):
    res = load(env)
    prefix = "" if env == "toy" else f"{env}_"
    seeds = sorted(res.keys())
    orders = sorted(res[seeds[0]].keys())

    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # ---- Fig 1: 审计矩阵（E / S，按种子平均） ----
    fig, axes = plt.subplots(2, len(orders), figsize=(4.2 * len(orders), 7.2))
    axes = np.atleast_2d(axes)
    for oi, order in enumerate(orders):
        for arm in ARMS:
            E = np.mean([np.array(res[s][order][arm]["E"]) for s in seeds], axis=0)
            S = np.mean([np.array(res[s][order][arm]["S"]) for s in seeds], axis=0)
            axes[0, oi].set_title(f"E — order {order}", fontsize=11)
            axes[1, oi].set_title(f"S — order {order}", fontsize=11)
    # 用 reservoir 臂作为示意矩阵（图中标注臂）
    for oi, order in enumerate(orders):
        E = np.mean([np.array(res[s][order]["reservoir"]["E"]) for s in seeds], axis=0)
        S = np.mean([np.array(res[s][order]["reservoir"]["S"]) for s in seeds], axis=0)
        im0 = axes[0, oi].imshow(E, cmap="viridis", aspect="auto")
        axes[0, oi].set_xticks([0, 1]); axes[0, oi].set_xticklabels(["A", "B"])
        axes[0, oi].set_yticks(range(E.shape[0]))
        axes[0, oi].set_yticklabels([f"k{i}" for i in range(E.shape[0])])
        axes[0, oi].set_ylabel("checkpoint")
        for i in range(E.shape[0]):
            for j in range(2):
                axes[0, oi].text(j, i, f"{E[i, j]:.1f}", ha="center", va="center",
                                 color="white", fontsize=8)
        plt.colorbar(im0, ax=axes[0, oi], shrink=0.8)
        im1 = axes[1, oi].imshow(S, cmap="viridis", aspect="auto", vmin=0, vmax=1)
        axes[1, oi].set_xticks([0, 1]); axes[1, oi].set_xticklabels(["A", "B"])
        axes[1, oi].set_yticks(range(S.shape[0]))
        axes[1, oi].set_yticklabels([f"k{i}" for i in range(S.shape[0])])
        axes[1, oi].set_ylabel("checkpoint")
        for i in range(S.shape[0]):
            for j in range(2):
                axes[1, oi].text(j, i, f"{S[i, j]:.2f}", ha="center", va="center",
                                 color="white", fontsize=8)
        plt.colorbar(im1, ax=axes[1, oi], shrink=0.8)
    fig.suptitle("Audit matrix (reservoir arm, seed-averaged)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / f"{prefix}fig_audit_matrix.png", dpi=150)
    plt.close(fig)

    # ---- Fig 2: 主比较 —— 旧情境遗忘下降 F = S[k0, old] − S[k1, old] ----
    # 每个 (seed, order, arm) 一个 F 值；正值 = 遗忘。
    fig, axes = plt.subplots(1, len(orders), figsize=(4.6 * len(orders), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for oi, order in enumerate(orders):
        old = old_regime(order)
        per_arm = {arm: [] for arm in ARMS}
        for s in seeds:
            for arm in ARMS:
                S = np.array(res[s][order][arm]["S"])
                F = S[0, old] - S[1, old]
                per_arm[arm].append(F)
        means = [np.mean(per_arm[a]) for a in ARMS]
        stds = [np.std(per_arm[a]) for a in ARMS]
        x = np.arange(len(ARMS))
        bars = axes[oi].bar(x, means, yerr=stds, capsize=4, color=["#c44", "#d95", "#6a8", "#4a9"])
        axes[oi].axhline(0, color="gray", lw=0.8, ls="--")
        axes[oi].set_xticks(x)
        axes[oi].set_xticklabels([ARM_LABEL[a] for a in ARMS], rotation=20, ha="right", fontsize=9)
        axes[oi].set_title(f"Forgetting drop on old regime — order {order}", fontsize=10)
        axes[oi].set_ylabel("F = S[k0,old] − S[k1,old]")
        for b, m in zip(bars, means):
            axes[oi].text(b.get_x() + b.get_width() / 2, m, f"{m:+.2f}",
                          ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    fig.suptitle("Main comparison (higher bar = more forgetting)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / f"{prefix}fig_main_comparison.png", dpi=150)
    plt.close(fig)

    # ---- Fig 3: 候选排序诊断 —— mean_R 箱线图（越低越接近环境最优） ----
    per_arm = {arm: [] for arm in ARMS}
    for s in seeds:
        for order in orders:
            for arm in ARMS:
                per_arm[arm].append(res[s][order][arm]["mean_R"])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.boxplot([per_arm[a] for a in ARMS], tick_labels=[ARM_LABEL[a] for a in ARMS])
    ax.set_ylabel("mean R_k(h)  (lower = better ranking)")
    ax.set_title("Candidate ranking diagnostic (across seeds × orders)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}fig_ranking_diagnostic.png", dpi=150)
    plt.close(fig)

    print("figures written to", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["toy", "sumo"], default="toy")
    a = ap.parse_args()
    make_figures(a.env)
