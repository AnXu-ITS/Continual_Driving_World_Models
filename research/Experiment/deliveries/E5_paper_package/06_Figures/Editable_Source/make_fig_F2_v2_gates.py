#!/usr/bin/env python3
"""
Figure F2 : E5 v2 development gates - Gate A PASS and Gate B FAIL.

Reads only the package's own v2_dev JSON. No SUMO, no GPU.

This figure is the visual record of why E5 v2 stopped. It must show both the PASS and the
FAIL with equal clarity, and it must be labelled DEVELOPMENT_ONLY so it can never be mistaken
for a 23-bundle formal result.

Run:  python make_fig_F2_v2_gates.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))
V2 = os.path.join(PKG, "03_E5_v2_Development")
OUT = os.path.abspath(os.path.join(HERE, ".."))


def jload(*parts):
    p = os.path.join(V2, *parts)
    with open(p) as f:
        return json.load(f)


def main():
    ga = jload("Gate_A_PASS", "gate_a_mechanism.json")
    gb = jload("Gate_B_FAIL", "gate_b_planner.json")

    fig = plt.figure(figsize=(13.0, 8.2))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.30)

    # ---- A1: mechanism engagement and response divergence --------------
    ax = fig.add_subplot(gs[0, 0])
    cands = list(ga["candidates"].keys())
    x = np.arange(len(cands))
    hs = [ga["candidates"][c]["holds_S"] for c in cands]
    hn = [ga["candidates"][c]["holds_N"] for c in cands]
    ax.bar(x - 0.18, hs, 0.36, label="S (late-yield)", color="#b2182b")
    ax.bar(x + 0.18, hn, 0.36, label="N (base)", color="#2166ac")
    for i, c in enumerate(cands):
        ax.text(i - 0.18, hs[i] + 4, str(hs[i]), ha="center", fontsize=7)
        ax.text(i + 0.18, hn[i] + 4, str(hn[i]), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cands, fontsize=7.5, rotation=12)
    ax.set_ylabel("late-yield hold engagements", fontsize=9)
    ax.set_title("F2a  GATE A: the S mechanism actually fires\n"
                 "N never fires it (mechanism is S-only by design)",
                 fontsize=9.5, weight="bold")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ---- A2: identical initial states ----------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ok = [ga["candidates"][c]["identical_initial_states"] for c in cands]
    diff = [ga["candidates"][c]["max_grid_diff"] for c in cands]
    cols = ["#1a9850" if o else "#b2182b" for o in ok]
    ax.bar(x, diff, color=cols)
    for i, (o, d) in enumerate(zip(ok, diff)):
        ax.text(i, d + max(diff) * 0.03 if max(diff) > 0 else 0.02,
                "identical\n(PASS)" if o else "DIFFERENT\n(FAIL)",
                ha="center", fontsize=7,
                color="#1a9850" if o else "#b2182b", weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cands, fontsize=7.5, rotation=12)
    ax.set_ylabel("max initial-state difference", fontsize=9)
    ax.set_title("F2b  GATE A: shared initial states\n"
                 "the historical rule coupled layout to mechanism",
                 fontsize=9.5, weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ---- A3: response divergence ---------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    mp = [ga["candidates"][c]["max_pos_diff"] for c in cands]
    ms = [ga["candidates"][c]["max_speed_diff"] for c in cands]
    ax.bar(x - 0.18, mp, 0.36, label="max position diff (m)", color="#762a83")
    ax.bar(x + 0.18, ms, 0.36, label="max speed diff (m/s)", color="#9970ab")
    ax.set_xticks(x)
    ax.set_xticklabels(cands, fontsize=7.5, rotation=12)
    ax.set_title("F2c  GATE A PASS: responses are distinguishable\n"
                 "same seeds, same exogenous ego actions",
                 fontsize=9.5, weight="bold")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ---- B1: the speed channel's action sensitivity ---------------------
    ax = fig.add_subplot(gs[1, 0])
    d = gb["pred_speed_delta_mean"]
    ax.bar([0], [d], 0.5, color="#2166ac")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks([0])
    ax.set_xticklabels([f"predicted speed\na_high(+1.0) - a_low(-1.0)"], fontsize=8)
    ax.set_ylabel("predicted speed difference (m/s)", fontsize=9)
    ax.set_title(f"F2d  GATE B: speed-channel sensitivity = {d:+.5f} m/s\n"
                 "a 2.0 m/s^2 command change moves the prediction by ~0.01 m/s",
                 fontsize=9.5, weight="bold")
    ax.text(0.5, 0.62, f"{d:+.5f} m/s", ha="center", fontsize=11, weight="bold",
            transform=ax.transAxes, color="#2166ac")
    ax.grid(axis="y", alpha=0.25)

    # ---- B2: the votes and the flips -----------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.bar([0, 1], [gb["votes_low"], gb["votes_high"]], color=["#1a9850", "#d73027"])
    ax.text(0, gb["votes_low"] + 3, str(gb["votes_low"]), ha="center", fontsize=9,
            weight="bold")
    ax.text(1, gb["votes_high"] + 3, str(gb["votes_high"]), ha="center", fontsize=9,
            weight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"a_low\n({gb['predeclared']['a_low']:+.1f})",
                        f"a_high\n({gb['predeclared']['a_high']:+.1f})"], fontsize=8)
    ax.set_ylabel("decision states won", fontsize=9)
    ax.set_title(f"F2e  GATE B FAIL: a_low wins {gb['votes_low']}/{gb['n_states']}\n"
                 f"winner flips from a predictor update: {gb['flips']}/{gb['flip_trials']}",
                 fontsize=9.5, weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ---- B3: cost margin before vs after the update ---------------------
    ax = fig.add_subplot(gs[1, 2])
    mb, ma = gb["margin_before_mean"], gb["margin_after_mean"]
    ax.bar([0, 1], [mb, ma], color=["#999999", "#2166ac"])
    ax.text(0, mb * 1.01, f"{mb:.6f}", ha="center", fontsize=8)
    ax.text(1, ma * 1.01, f"{ma:.6f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["before update", "after update"], fontsize=8)
    ax.set_ylabel("mean cost margin |cost(low) - cost(high)|", fontsize=9)
    ax.set_ylim(0, max(mb, ma) * 1.25)
    ax.set_title("F2f  The update DOES move the task term\n"
                 "(margin changes) but never flips the winner",
                 fontsize=9.5, weight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("E5 v2 = DEVELOPMENT_ONLY   |   Gate A PASS, Gate B FAIL   |   "
                 "STOPPED_AT_GATE_B / NO_GO_FORMAL",
                 fontsize=12.5, weight="bold", color="#b2182b")
    fig.text(0.005, 0.004,
             "Source: 03_E5_v2_Development/Gate_A_PASS/gate_a_mechanism.json and "
             "Gate_B_FAIL/gate_b_planner.json. These are bounded development measurements on "
             "an unreleased revision. They are NOT 23-bundle formal results and must never be "
             "reported as such.", fontsize=6.5, color="#555555")

    for ext in ("svg", "png"):
        p = os.path.join(OUT, "PDF_or_SVG" if ext == "svg" else "PNG_Previews",
                         f"F2_v2_gates.{ext}")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print("wrote", p)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
