"""§9.2 可复现性 gate：相同前缀 + 相同后续命令 → 结果必须一致。

对 toy env（确定性）验证；对 SUMO 需改为"从 episode 起点重放前缀到分叉点"（见 sumo_scenario.replay_to_branch）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.toy_env import RampMergeEnv, InitCondition


def run_same_prefix_same_command(env: RampMergeEnv, regime: str, n_steps: int = 20,
                                 command: float = 0.5) -> bool:
    rng = np.random.default_rng(0)
    init = InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0)

    def one_run():
        env.reset(regime, init)
        states = []
        for _ in range(n_steps):
            _, done, _ = env.step(command)
            states.append(env.state.copy())
            if done:
                break
        return np.array(states)

    a = one_run()
    b = one_run()
    return bool(np.allclose(a, b, atol=1e-9))


if __name__ == "__main__":
    env = RampMergeEnv()
    ok = run_same_prefix_same_command(env, "A")
    print(f"相同前缀 + 相同命令 可复现: {ok}")
    sys.exit(0 if ok else 1)
