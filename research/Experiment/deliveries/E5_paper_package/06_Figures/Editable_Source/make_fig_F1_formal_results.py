#!/usr/bin/env python3
"""
Figure F1 : E5 v1 formal results at the bundle level.

Reads ONLY the package's own data files, so it runs on a plain Windows machine with
numpy + matplotlib and no SUMO, no GPU and no checkpoints.

The scientific point this figure must NOT obscure: the primary endpoint's bootstrap interval
SPANS ZERO and the per-bundle effects have mixed sign, so it is annotated "direction
undetermined" rather than being drawn as an improvement.

Run:  python make_fig_F1_formal_results.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(PKG, "02_E5_v1_Formal_Results")
RECOMP = os.path.join(DATA, "Independent_Recomputation",
                      "independent_recomputation.json")
CHECK1 = os.path.join(DATA, "Statistical_Analysis", "check1_formal.json")
OUT = os.path.abspath(os.path.join(HERE, ".."))


def load():
    with open(RECOMP) as f:
        r = json.load(f)
    with open(CHECK1) as f:
        c = json.load(f)
    return r, c


def panel_forest(ax, values, boot, mean, title, xlabel, note=None):
    v = np.asarray(values, float)
    n = len(v)
    y = np.arange(n)
    colors = ["#2166ac" if x > 0 else "#b2182b" for x in v]
    ax.barh(y, v, color=colors, height=0.72)
    ax.axvline(0.0, color="k", lw=1.0)
    ax.axvline(mean, color="#444444", lw=1.0, ls="--",
               label=f"mean {mean:+.5f}")
    if boot:
        ax.axvspan(boot["lo"], boot["hi"], color="#999999", alpha=0.18, zorder=0,
                   label=f"bootstrap 95% [{boot['lo']:+.5f}, {boot['hi']:+.5f}]")
    ax.set_yticks(y)
    ax.set_yticklabels([f"b{i:02d}" for i in range(n)], fontsize=6)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, weight="bold")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    if note:
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7.5,
                style="italic", color="#333333")


def main():
    r, c = load()
    eff = r["effects"]
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1.5, 1.1], hspace=0.42, wspace=0.22)

    # ---- R_N_pred, the primary endpoint ----
    pe = eff["R_N_pred"]["P-E"]
    ax = fig.add_subplot(gs[0, :])
    panel_forest(ax, pe["values"], pe["bootstrap"], pe["mean"],
                 "F1a  PRIMARY ENDPOINT  R_N_pred : P - E, per bundle (23 bundles)\n"
                 "bootstrap interval spans zero and signs are mixed  ->  "
                 "DIRECTION UNDETERMINED",
                 "paired bundle effect on R_N_pred",
                 note=f"per-bundle +{pe['n_positive']} / -{pe['n_negative']},  "
                      f"sign_flips={pe['sign_flips']},  n_boot={pe['bootstrap']['n_boot']}")

    # ---- E-F procedural control (exactly zero by construction) ----
    ax = fig.add_subplot(gs[1, 0])
    ef = eff["R_N_pred"]["E-F"]
    panel_forest(ax, ef["values"], None, ef["mean"],
                 "F1b  PROCEDURAL CONTROL  R_N_pred : E - F\n"
                 "exactly zero by construction (F never adapts)",
                 "paired bundle effect")

    # ---- Condition 1 online paired probe ----
    ax = fig.add_subplot(gs[1, 1])
    ed = c["E_delta_vs_ref_mean"]
    bs = c["E_delta_bootstrap"]
    ax.axvline(0, color="k", lw=1.0)
    ax.barh([1], [ed], color="#2166ac", height=0.4,
            label=f"E delta vs frozen ref  {ed:+.6f}")
    ax.errorbar([ed], [1], xerr=[[ed - bs["lo"]], [bs["hi"] - ed]], fmt="none",
                ecolor="k", capsize=4, lw=1.2)
    ax.barh([0], [c["F_delta_vs_ref_mean"]], color="#999999", height=0.4,
            label=f"F delta vs frozen ref  {c['F_delta_vs_ref_mean']:+.6f}")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["F\n(control)", "E"], fontsize=9)
    ax.set_xlim(min(bs["lo"] * 1.15, -0.001), max(bs["hi"] * 1.15, 0.001))
    ax.axvspan(bs["lo"], bs["hi"], color="#2166ac", alpha=0.12, zorder=0)
    ax.set_xlabel("delta vs frozen reference (online paired probe)", fontsize=9)
    ax.set_title("F1c  CONDITION 1 online paired probe\n"
                 f"E negative in {c['E_negative_bundles']}/{c['n_bundles']} bundles",
                 fontsize=10, weight="bold")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # ---- the other three quantities, with their allowed interpretation ----
    ax = fig.add_subplot(gs[2, 0])
    labels, means, los, his = [], [], [], []
    for key in ("transfer_S_pred", "return_N_pred", "R_N_geo"):
        e = eff[key]["P-E"]
        labels.append(key)
        means.append(e["mean"])
        los.append(e["bootstrap"]["lo"])
        his.append(e["bootstrap"]["hi"])
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=[np.asarray(means) - los, np.asarray(his) - np.asarray(means)],
                fmt="o", capsize=5, color="#2166ac", ecolor="#444444")
    ax.axhline(0, color="k", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=12)
    ax.set_ylabel("P - E mean (95% bootstrap)", fontsize=9)
    ax.set_title("F1d  Secondary quantities: all intervals include zero\n"
                 "R_N_geo is a RESTRICTED DIAGNOSTIC, not a primary claim",
                 fontsize=10, weight="bold")
    ax.grid(alpha=0.25)

    # ---- the evidence-boundary table as a figure ----
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    rows = [
        ["Quantity", "Status", "Allowed in writing?"],
        ["R_N_pred  P-E", "inconclusive", "NO - direction undetermined"],
        ["Condition 1 probe", "formal, old impl.", "latent-prediction layer only"],
        ["Driving safety", "guard rail, 2/207", "NO - invalid/limited"],
        ["R_N_geo", "restricted diagnostic", "NO - not a primary claim"],
        ["Action/control output", "uncontrolled", "NO - not controlled"],
    ]
    # The table is wide, so it is drawn with explicit column widths inside axes
    # coordinates. An earlier version used auto sizing and the last column was clipped.
    short = [[r0, r1, r2.replace("NO - ", "NO: ")] for r0, r1, r2 in rows[1:]]
    tb = ax.table(cellText=short, colLabels=rows[0], loc="center", cellLoc="left",
                  colWidths=[0.30, 0.26, 0.44])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.0)
    tb.scale(1.0, 1.45)
    for j in range(3):
        tb[0, j].set_facecolor("#dddddd")
        tb[0, j].set_text_props(weight="bold")
    for i in range(1, len(short) + 1):
        tb[i, 2].set_text_props(color="#b2182b" if short[i - 1][2].startswith("NO") else "k")
    ax.set_title("F1e  Evidence boundary (see Claims_Evidence_Matrix.md)",
                 fontsize=10, weight="bold")

    fig.suptitle("E5 v1 formal results - 23-bundle paired design (E5_v2 = DEVELOPMENT_ONLY, "
                 "not shown here)", fontsize=12, weight="bold")
    fig.text(0.005, 0.004,
             "Source: 02_E5_v1_Formal_Results/Independent_Recomputation/"
             "independent_recomputation.json and Statistical_Analysis/check1_formal.json. "
             "No result was recomputed here; this figure only re-plots recorded values.",
             fontsize=6.5, color="#555555")

    for ext in ("svg", "png"):
        p = os.path.join(OUT, "PDF_or_SVG" if ext == "svg" else "PNG_Previews",
                         f"F1_v1_formal_results.{ext}")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print("wrote", p)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
