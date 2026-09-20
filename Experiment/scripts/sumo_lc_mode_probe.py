"""诊断：同一规则在 512/256 下 A/B 合流可行性（定位执行约束与并线门的失配，非自动回退）。

结论将写入 FINAL_DEV_DECISION：LC_SAFE_GAP=14m 来自 toy Krauss 间隙启发，而 SUMO 512 的
"尊重他车速度/制动间隙"要求更大纵向间隙，故 512 下换道请求始终被拒；256（仅避免即时碰撞）
与 14m 门一致。此脚本只做诊断，不修改 src 中冻结的 LC_MODE_EGO。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import traci  # noqa: E402
from src.env.toy_env import InitCondition, I_LE, I_XT, I_XL, I_VE, I_VT  # noqa: E402
from src.env.sumo_scenario import SumoRampMerge, HAVE_SUMO, LC_SAFE_GAP, MAIN_OUT, EGO  # noqa: E402

LC = LC_SAFE_GAP


def rule(obs):
    l_e, gt, gl, ve, vt = (float(obs[I_LE]), float(obs[I_XT]), float(obs[I_XL]),
                           float(obs[I_VE]), float(obs[I_VT]))
    if l_e >= 1.0:
        return float(np.clip(0.6 * (vt - ve), -1.5, 1.5))
    if gl < LC:
        return -1.5
    if gt < 0.0:
        margin = 2.0
    elif gt < LC:
        margin = 1.0
    else:
        margin = 0.0
    v_tgt = min(vt + margin, 16.5)
    return float(np.clip(1.5 * (v_tgt - ve), -2.0, 2.4))


def run_episode(env, regime, init, mode):
    obs = env.reset(regime, init)
    entered = False
    for t in range(200):
        gt, gl = float(obs[I_XT]), float(obs[I_XL])
        road = traci.vehicle.getRoadID(EGO)
        lane = traci.vehicle.getLaneIndex(EGO)
        on_accel = (road == MAIN_OUT and lane == 1)
        gate = on_accel and gt >= LC and gl >= LC
        if gate and not entered:
            entered = True
            traci.vehicle.setLaneChangeMode(EGO, int(mode))
        if gate:
            traci.vehicle.changeLane(EGO, 0, 100.0)
        obs, done, info = env.step(rule(obs))
        if done:
            return {"merged": bool(info.get("merged")), "collision": bool(info.get("collision")),
                    "tailgate": bool(info.get("tailgate")), "timeout": bool(info.get("timeout")),
                    "steps": t + 1, "entered_window": entered,
                    "final_lane": traci.vehicle.getLaneIndex(EGO) if EGO in traci.vehicle.getIDList() else -1,
                    "final_gt": round(gt, 2), "final_gl": round(gl, 2)}
    return {"merged": False, "collision": False, "tailgate": False, "timeout": True,
            "steps": 200, "entered_window": entered,
            "final_lane": traci.vehicle.getLaneIndex(EGO), "final_gt": round(float(obs[I_XT]), 2),
            "final_gl": round(float(obs[I_XL]), 2)}


def main():
    if not HAVE_SUMO:
        print("SKIP"); return
    inits = [
        ("g14_rs-2", InitCondition(initial_gap=14.0, relative_speed=-2.0, main_speed=14.0, seed=0)),
        ("g16_rs-1", InitCondition(initial_gap=16.0, relative_speed=-1.0, main_speed=14.0, seed=1)),
        ("g18_rs-1", InitCondition(initial_gap=18.0, relative_speed=-1.0, main_speed=14.0, seed=2)),
    ]
    for mode in (512, 256):
        env = SumoRampMerge.from_defaults("A")
        try:
            for regime in ("A", "B"):
                for key, init in inits:
                    r = run_episode(env, regime, init, mode)
                    print(f"  mode={mode} {regime}/{key}: merged={r['merged']} "
                          f"collision={r['collision']} entered_window={r['entered_window']} "
                          f"final_lane={r['final_lane']} gt={r['final_gt']} gl={r['final_gl']} steps={r['steps']}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
