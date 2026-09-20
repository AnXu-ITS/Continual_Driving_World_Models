"""Layer 1 · SUMO 合流可行性见证（公开规则策略，使用提交后的 LC_MODE_EGO，§5.2）。

用一条公开、可审计的状态反馈规则，在开发初始条件网格上检查 A/B 是否各有在提交的 lane-change mode
与现有终止定义下完成合流的例子。成功例是可行性见证（不是分布成功率估计，也不筛选正式测试初态）；
找不到成功例只说明"尚未展示可行性"，不证明物理不可能。

输出：results/sumo_feasibility_witness.csv（逐步轨迹 + 换道请求/成功对应）+ .json（汇总）。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.toy_env import InitCondition, I_LE, I_XT, I_XL, I_VE, I_VT, I_INTENT  # noqa: E402
from src.env.sumo_scenario import (SumoRampMerge, HAVE_SUMO, LC_SAFE_GAP, MAIN_OUT,  # noqa: E402
                                   LC_MODE_EGO)

LC = LC_SAFE_GAP


def rule_policy(obs: np.ndarray) -> float:
    """公开规则（v2）：速度封顶在主线流附近，缓慢穿过 trail–lead 间隙，避免冲过 lead。

    关键：自车速度上限约 16.5 m/s（≈主线 15 m/s + 余量），不冲 VMAX=25；否则 4m 并线窗口
    一秒即被越过并追尾 lead。
    """
    l_e, gap_trail, gap_lead, v_e, v_t = (float(obs[I_LE]), float(obs[I_XT]),
                                          float(obs[I_XL]), float(obs[I_VE]), float(obs[I_VT]))
    if l_e >= 1.0:                      # 已上主线：匹配主路速度
        return float(np.clip(0.6 * (v_t - v_e), -1.5, 1.5))
    if gap_lead < LC:                   # 距 lead 不足，先收油避免贴前
        return -1.5
    if gap_trail < 0.0:                 # 仍在 trail 后方：以 +2 m/s 余量追近
        margin = 2.0
    elif gap_trail < LC:                # 0..14：缓慢前插
        margin = 1.0
    else:                               # 并线窗口：与主路速度一致
        margin = 0.0
    v_tgt = min(v_t + margin, 16.5)     # 绝对速度封顶，避免越过 lead
    return float(np.clip(1.5 * (v_tgt - v_e), -2.0, 2.4))


def run_episode(env: SumoRampMerge, regime: str, init: InitCondition, max_steps: int = 150):
    obs = env.reset(regime, init)
    rows = []
    prev_lane = None
    for t in range(max_steps):
        road = _road(env); lane = _lane(env)
        gate_open = (float(obs[I_XT]) >= LC and float(obs[I_XL]) >= LC)
        requested = bool(road == MAIN_OUT and lane == 1 and gate_open)
        lane_changed = bool(prev_lane == 1 and lane == 0)
        a = rule_policy(obs)
        rows.append({
            "regime": regime, "init": _init_key(init), "t": t,
            "gap_trail": round(float(obs[I_XT]), 2), "gap_lead": round(float(obs[I_XL]), 2),
            "v_e": round(float(obs[I_VE]), 2), "v_trail": round(float(obs[I_VT]), 2),
            "l_e": int(obs[I_LE]), "intent": int(obs[I_INTENT]),
            "road": road, "lane": lane, "gate_open": gate_open,
            "lc_requested": requested, "lc_executed": lane_changed,
            "action": a,
        })
        prev_lane = lane
        obs, done, info = env.step(a)
        if done:
            rows.append({"regime": regime, "init": _init_key(init), "t": t + 1,
                         "gap_trail": round(float(obs[I_XT]), 2), "gap_lead": round(float(obs[I_XL]), 2),
                         "v_e": round(float(obs[I_VE]), 2), "v_trail": round(float(obs[I_VT]), 2),
                         "l_e": int(obs[I_LE]), "intent": int(obs[I_INTENT]),
                         "road": _road(env), "lane": _lane(env), "gate_open": False,
                         "lc_requested": False, "lc_executed": False, "action": float("nan"),
                         "done": True})
            break
    term = {k: bool(info.get(k)) for k in ("merged", "collision", "tailgate", "timeout")}
    return rows, term, {"collisions": env.audit.collisions,
                        "teleports_or_removals": env.audit.teleports_or_removals,
                        "commands_constrained": env.audit.commands_constrained,
                        "lc_requests": sum(1 for r in rows if r["lc_requested"]),
                        "lc_executed": sum(1 for r in rows if r["lc_executed"])}


def _road(env):
    try:
        import traci; traci.switch(env._label)
        return str(traci.vehicle.getRoadID("ego"))
    except Exception:
        return "gone"


def _lane(env):
    try:
        import traci; traci.switch(env._label)
        return int(traci.vehicle.getLaneIndex("ego"))
    except Exception:
        return -1


def _init_key(init: InitCondition) -> str:
    return f"g{init.initial_gap:g}_rs{init.relative_speed:g}_ms{init.main_speed:g}"


def main():
    if not HAVE_SUMO:
        print("SKIP: 未安装 SUMO/traci"); return
    env = SumoRampMerge.from_defaults("A")
    inits = [
        InitCondition(initial_gap=14.0, relative_speed=-2.0, main_speed=14.0, seed=0),
        InitCondition(initial_gap=16.0, relative_speed=-1.0, main_speed=14.0, seed=1),
        InitCondition(initial_gap=18.0, relative_speed=-1.0, main_speed=14.0, seed=2),
        InitCondition(initial_gap=20.0, relative_speed=0.0, main_speed=14.0, seed=3),
        InitCondition(initial_gap=22.0, relative_speed=-1.0, main_speed=14.0, seed=4),
        InitCondition(initial_gap=24.0, relative_speed=-2.0, main_speed=14.0, seed=5),
    ]
    all_rows = []
    summary = []
    for regime in ("A", "B"):
        for init in inits:
            rows, term, aud = run_episode(env, regime, init)
            all_rows.extend(rows)
            summary.append({"regime": regime, "init": _init_key(init),
                            "termination": term, "safety": aud, "n_steps": len(rows) - (1 if rows and "done" in rows[-1] else 0)})
            tag = f"{regime}/{_init_key(init)}"
            print(f"  {tag}: term={term} lc_req={aud['lc_requests']} lc_ok={aud['lc_executed']} "
                  f"constrained={aud['commands_constrained']}")

    out_csv = ROOT / "results" / "sumo_feasibility_witness.csv"
    out_csv.parent.mkdir(exist_ok=True)
    fields = ["regime", "init", "t", "gap_trail", "gap_lead", "v_e", "v_trail", "l_e", "intent",
              "road", "lane", "gate_open", "lc_requested", "lc_executed", "action", "done"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            r.setdefault("done", False)
            w.writerow(r)
    merged = {r: [s for s in summary if s["regime"] == r and s["termination"]["merged"]]
              for r in ("A", "B")}
    out_json = ROOT / "results" / "sumo_feasibility_witness.json"
    out_json.write_text(json.dumps({"rule": "rule_policy (state feedback, gap-based, no learned model)",
                                    "lc_mode": int(LC_MODE_EGO), "lc_safe_gap": LC,
                                    "merged_witnesses": {k: [s["init"] for s in v] for k, v in merged.items()},
                                    "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out_csv.name} ({len(all_rows)} rows) and {out_json.name}")
    print(f"merged witnesses: A={merged['A']} B={merged['B']}")


if __name__ == "__main__":
    main()
