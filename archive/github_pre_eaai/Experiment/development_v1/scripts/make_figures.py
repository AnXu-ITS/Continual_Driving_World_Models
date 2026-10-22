"""从 experiment_results.json 生成论文用图（§8）。

用法：python scripts/make_figures.py [--env toy|sumo]
读取 results/experiment_results{,_sumo}.json（新 schema），输出三张 PNG 到 results/。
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


def load(env="toy"):
    name = "experiment_results.json" if env == "toy" else f"experiment_results_{env}.json"
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def _seeds_orders(res):
    seeds = sorted(res["seeds"].keys())
    orders = res.get("orders") or sorted(res["seeds"][seeds[0]].keys())
    return seeds, orders


def _arm(res, s, order, arm):
    return res["seeds"][s][order]["arms"][arm]


def _old_col(order):
    return 0 if order[0] == "A" else 1


def make_figures(env="toy"):
    res = load(env)
    prefix = "" if env == "toy" else f"{env}_"
    seeds, orders = _seeds_orders(res)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    # ---- Fig 1: 审计矩阵（reservoir 臂 E / S，按种子平均）----
    fig, axes = plt.subplots(2, len(orders), figsize=(4.2 * len(orders), 7.2), squeeze=False)
    for oi, order in enumerate(orders):
        E = np.mean([np.array(_arm(res, s, order, "reservoir")["E"]) for s in seeds], axis=0)
        S = np.mean([np.array(_arm(res, s, order, "reservoir")["S"]) for s in seeds], axis=0)
        axes[0, oi].set_title(f"E (cond NLL) — order {order}", fontsize=11)
        axes[1, oi].set_title(f"S (success) — order {order}", fontsize=11)
        im0 = axes[0, oi].imshow(E, cmap="viridis", aspect="auto")
        axes[0, oi].set_xticks([0, 1]); axes[0, oi].set_xticklabels(["A", "B"])
        axes[0, oi].set_yticks(range(E.shape[0]))
        axes[0, oi].set_yticklabels([f"k{i}" for i in range(E.shape[0])])
        axes[0, oi].set_ylabel("checkpoint")
        for i in range(E.shape[0]):
            for j in range(2):
                axes[0, oi].text(j, i, f"{E[i, j]:.2f}", ha="center", va="center",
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

    # ---- Fig 2: 主比较 —— 主时点 ΔE = E_fifo − E_res, ΔS = S_res − S_fifo ----
    fig, axes = plt.subplots(1, len(orders), figsize=(4.6 * len(orders), 3.8), sharey=False, squeeze=False)
    for oi, order in enumerate(orders):
        old = _old_col(order)
        dE, dS = [], []
        for s in seeds:
            k_main = res["seeds"][s][order]["k_main"]
            Ef = np.array(_arm(res, s, order, "fifo")["E"])[k_main, old]
            Er = np.array(_arm(res, s, order, "reservoir")["E"])[k_main, old]
            Sf = np.array(_arm(res, s, order, "fifo")["S"])[k_main, old]
            Sr = np.array(_arm(res, s, order, "reservoir")["S"])[k_main, old]
            dE.append(Ef - Er)
            dS.append(Sr - Sf)
        x = np.arange(2)
        means = [np.mean(dE), np.mean(dS)]
        stds = [np.std(dE), np.std(dS)]
        ax = axes[0, oi]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=["#c44", "#4a9"])
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(["ΔE (FIFO−Res)", "ΔS (Res−FIFO)"], fontsize=9)
        ax.set_title(f"Main checkpoint — order {order}", fontsize=10)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m, f"{m:+.3f}",
                    ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    fig.suptitle("Main comparison at 'B learned, A not relearned'", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / f"{prefix}fig_main_comparison.png", dpi=150)
    plt.close(fig)

    # ---- Fig 3: 候选排序诊断 —— mean_R 箱线图（越低越接近环境最优）----
    per_arm = {arm: [] for arm in ARMS}
    for s in seeds:
        for order in orders:
            for arm in ARMS:
                per_arm[arm].append(_arm(res, s, order, arm)["mean_R"])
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
