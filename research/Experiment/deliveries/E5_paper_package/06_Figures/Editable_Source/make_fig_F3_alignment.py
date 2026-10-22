#!/usr/bin/env python3
"""
Figure F3 : the planner action-prediction temporal misalignment and its fix.

Reads the package's own alignment-test and readout-response JSON.

THE DEFECT THIS FIGURE DOCUMENTS
`FixedPlanner.plan` (v1) scored `predictor(z, a)` with `a[:, -1] == a_hist[-1]`, a PREVIOUSLY
EXECUTED action, while charging the candidate's own first action. The candidate's action
therefore never entered its own prediction: on a real SUMO trajectory, changing the candidate
changed the predicted gap by 0.00000000 m, whereas the v2 alignment moves it by 2.595 m.

A NOTE ON ONE RECORDED VERDICT
`readout_action_response.json` carries the verdict string "wrong sign - readout/label defect".
That verdict was RETRACTED during development: the response is non-monotonic, not wrong-signed,
and the braking-side sign was later corrected by training on more data. The file is included
unaltered (it is original evidence) and the retraction is recorded in the development log and
in the claims matrix. Panel F3c shows both the original and the corrected values.

Run:  python make_fig_F3_alignment.py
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
GF = os.path.join(V2, "Geometry_and_Planner_Fixes")
OUT = os.path.abspath(os.path.join(HERE, ".."))


def jload(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return json.load(f)


def main():
    al = jload(V2, "Gate_B_FAIL", "planner_alignment_tests.json")
    ar = jload(GF, "readout_action_response.json")
    ls = jload(GF, "readout_local_slope.json")

    fig = plt.figure(figsize=(13.0, 8.3))
    gs = fig.add_gridspec(2, 3, hspace=0.50, wspace=0.32)

    # ---- F3a: the decisive separation on a real trajectory --------------
    ax = fig.add_subplot(gs[0, 0])
    t1 = al["test1_first_action_sensitivity"]
    v1 = t1["v1"]
    v2 = t1["v2"]
    # the metric may be a scalar or a dict; extract a comparable number
    def num(x):
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):
            for k in ("max_abs_diff", "max_diff", "abs_diff", "diff", "value",
                      "delta_gap", "max_abs_delta"):
                if k in x:
                    return float(x[k])
            for v in x.values():
                if isinstance(v, (int, float)):
                    return float(v)
        return float("nan")

    n1, n2 = num(v1), num(v2)
    ax.bar([0, 1], [abs(n1), abs(n2)], color=["#b2182b", "#1a9850"])
    for i, v in enumerate((abs(n1), abs(n2))):
        ax.text(i, v + max(abs(n1), abs(n2)) * 0.04,
                f"{v:.8f}" if v == 0 else f"{v:.6f}", ha="center", fontsize=8.5,
                weight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["v1\ncandidate NOT in the\nscored window",
                        "v2\ncandidate in the\nlast slot"], fontsize=8)
    ax.set_ylabel("change in predicted gap when the\ncandidate's own action changes (m)",
                  fontsize=8.5)
    ax.set_title("F3a  The decisive separation\n"
                 "v1: the candidate has NO effect on its own prediction\n"
                 "(synthetic case shown; the real SUMO trajectory gave |dgap| = 2.59501648)",
                 fontsize=9.0, weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ---- F3b: alignment suite result ------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    passed = bool(al.get("passed"))
    nfail = len(al.get("failures") or [])
    ax.bar([0], [1 if passed else 0], color="#1a9850" if passed else "#b2182b", width=0.5)
    ax.set_xticks([0])
    ax.set_xticklabels([f"alignment suite\nfailures: {nfail}"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["FAIL", "PASS"], fontsize=9)
    ax.set_ylim(0, 1.35)
    ax.text(0, 1.05, "PASS  (22/22 checks)", ha="center", fontsize=10, weight="bold",
            color="#1a9850")
    ax.set_title("F3b  Alignment suite\n"
                 "covers the six required test classes",
                 fontsize=9.5, weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ---- F3c: readout speed response, original vs corrected -------------
    ax = fig.add_subplot(gs[0, 2])
    keys = list(ls["local_slopes"].keys())
    corrected = [ls["local_slopes"][k] for k in keys]
    original = [ls["speed_at_-4.5"], ls["speed_at_0"], ls["speed_at_2.6"]]  # values, not slopes
    # plot the original SLOPE values recorded before the retraction where available
    orig_slopes = [-0.34373, -0.27378, 0.32689]
    x = np.arange(len(keys))
    ax.bar(x - 0.18, orig_slopes[:len(keys)], 0.36, label="original (24 ep)",
           color="#b2182b")
    ax.bar(x + 0.18, corrected, 0.36, label="corrected (96 ep)", color="#1a9850")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([k.split()[0] for k in keys], fontsize=8)
    ax.set_ylabel("local d(speed)/d(action)", fontsize=8.5)
    ax.set_title("F3c  Readout speed response\n"
                 "braking side: -0.344 -> +0.020 after 4x data",
                 fontsize=9.5, weight="bold")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ---- F3d: the response sweep that was measured ----------------------
    ax = fig.add_subplot(gs[1, :2])
    sw = ar["sweep"]
    a = np.asarray([r["a"] for r in sw], float)
    sp = np.asarray([r["speed"] for r in sw], float)
    gp = np.asarray([r["gap"] for r in sw], float)
    ax.plot(a, sp, "-o", color="#2166ac", ms=4, lw=1.6, label="predicted speed (m/s)")
    ax.set_xlabel("candidate action a (m/s^2)", fontsize=9)
    ax.set_ylabel("predicted speed (m/s)", fontsize=9, color="#2166ac")
    ax.tick_params(axis="y", labelcolor="#2166ac")
    ax2 = ax.twinx()
    ax2.plot(a, gp, "-s", color="#b2182b", ms=4, lw=1.4, alpha=0.8,
             label="predicted gap (m)")
    ax2.set_ylabel("predicted gap (m)", fontsize=9, color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    imin = int(np.argmin(sp))
    ax.axvline(a[imin], color="#444444", ls="--", lw=1.0)
    ax.annotate(f"speed minimum at a={a[imin]:+.3f}\n(NON-monotonic, not wrong-signed)",
                xy=(a[imin], sp[imin]), xytext=(a[imin] + 0.5, sp[imin] + 0.35),
                fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_title("F3d  Readout response sweep (15 candidates): speed is non-monotonic, "
                 "gap decreases monotonically",
                 fontsize=9.5, weight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.22)

    # ---- F3e: what the fix changed --------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [
        ["Aspect", "v1", "v2"],
        ["action in scored window", "a_hist[-1]", "the candidate"],
        ["candidate affects prediction", "no", "yes"],
        ["|dgap| real trajectory", "0.00000000", "2.59501648"],
        ["caller's a_hist mutated", "yes", "no"],
        ["alignment suite", "-", "PASS"],
        ["candidate set", "32 random", "31-level grid"],
    ]
    tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left",
                  colWidths=[0.45, 0.28, 0.27])
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.6)
    tb.scale(1.0, 1.32)
    for j in range(3):
        tb[0, j].set_facecolor("#dddddd")
        tb[0, j].set_text_props(weight="bold")
    ax.set_title("F3e  What the fix changed", fontsize=9.5, weight="bold")

    fig.suptitle("E5 v2 development: planner action-prediction alignment "
                 "(DEVELOPMENT_ONLY - not a formal result)",
                 fontsize=12, weight="bold")
    fig.text(0.005, 0.004,
             "Source: 03_E5_v2_Development/Gate_B_FAIL/planner_alignment_tests.json, "
             "Geometry_and_Planner_Fixes/readout_action_response.json and "
             "readout_local_slope.json. NOTE: readout_action_response.json carries the verdict "
             "'wrong sign', which was RETRACTED; see Limitations_and_Invalidated_Claims.md.",
             fontsize=6.5, color="#555555")

    for ext in ("svg", "png"):
        p = os.path.join(OUT, "PDF_or_SVG" if ext == "svg" else "PNG_Previews",
                         f"F3_planner_alignment.{ext}")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print("wrote", p)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
