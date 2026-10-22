"""SUMO 场景验证清单（一条命令跑完，§9 交付前自检）。

运行：python scripts/verify_sumo_scenario.py
前置：已安装 SUMO 1.18+ 并加入 PATH；`pip install traci`；可选设 SUMO_HOME。
验证项：
  1. sumo_scenario 可 import / py_compile（无 SUMO 时 graceful RuntimeError）。
  2. reset 后 6 车全部离场、obs 为 8 维、obs0 语义与 toy 一致。
  3. A/B 同策略跑完整 episode：A 应更早 merged（让行→间隙打开）。
  4. response_differs(A)=True；check_reproducibility=True。
  5. SafetyAudit 无碰撞、无异常 teleport/removal。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.sumo_scenario import SumoRampMerge, HAVE_SUMO            # noqa: E402
from src.env.toy_env import InitCondition                              # noqa: E402


def run_episode(env, regime, action=1.0, max_steps=140):
    env.reset(regime)
    for _ in range(max_steps):
        _, done, info = env.step(action)
        if done:
            return info
    return {"merged": False, "collision": False, "tailgate": False, "timeout": True}


def main() -> int:
    if not HAVE_SUMO:
        print("SKIP: 未安装 SUMO/traci（模块仍可 import，但无法运行场景）。")
        return 0

    ok = True
    env = SumoRampMerge.from_defaults("A")
    init = InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0)

    # 2) 初始观测
    obs = env.reset("A", init)
    n_veh = len(__import__("traci").vehicle.getIDList())
    checks = [
        ("obs 8 维", obs.shape == (8,)),
        ("6 车离场", n_veh == 6),
        ("obs0 语义", abs(obs[3] - (-18.0)) < 1e-6 and abs(obs[5] - 50.0) < 1e-6
                      and abs(obs[1] - 12.0) < 1e-6),
    ]
    for name, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}  obs0={[round(x,1) for x in obs]} n_veh={n_veh}")
        ok &= passed

    # 3) A/B 同策略 episode
    info_a = run_episode(env, "A", action=1.0)
    info_b = run_episode(env, "B", action=1.0)
    sep = info_a["merged"] and (not info_b["merged"] or info_a.get("gap", 0) > info_b.get("gap", 0))
    print(f"[{'PASS' if sep else 'WARN'}] A/B 分离  A={info_a}  B={info_b}")
    ok &= sep

    # 4) response_differs / reproducibility
    rd = env.response_differs("A", init, (0.0, 1.5))
    print(f"[{'PASS' if rd else 'FAIL'}] response_differs(A)={rd}")
    ok &= rd

    env.reset("A", init)
    for a in [1.0, 0.5, 1.5, 0.0]:
        env.step(a)
    rep = env.check_reproducibility()
    print(f"[{'PASS' if rep else 'FAIL'}] check_reproducibility={rep}  (max_diff={getattr(env,'_repro_max_diff',None)})")
    ok &= rep

    # 5) SafetyAudit
    aud = env.audit
    clean = aud.collisions == 0 and aud.teleports_or_removals == 0
    print(f"[{'PASS' if clean else 'WARN'}] SafetyAudit 无碰撞/无异常移除  audit={aud}")
    ok &= clean

    env.close()
    print("=" * 50)
    print("ALL PASS" if ok else "SOME CHECKS FAILED / WARN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
