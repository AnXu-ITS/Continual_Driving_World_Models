"""确定性的对象状态匝道并线环境（无 SUMO 依赖，供开发/单元测试/可辨识性诊断）。

§7.3 语义：只改变"主路车对自车并线意图的响应规律"（A=yield / B=no_yield）。
- 状态由模拟器提供（对象状态），无相机/传感器噪声。
- 响应取决于自车位置、相对运动与并线行为。
- A/B 保留相同物理、跟驰/安全规则、交通规模、任务目标；B 不会故意撞击自车。

观测采用 ego 相对坐标（有界）：`gap_trail = x_e − x_trail`（自车领先 trailing 的纵向距离，
>0 表示自车在前）、`gap_lead = x_lead − x_e`（leading 领先自车的纵向距离，>0 表示 leading 在前）。
这样避免绝对位置随 episode 无界增长（0→几百米）导致学习型 WM 归一化失配、多步 rollout 误差发散。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import regimes

# 观测布局（与 WorldModel 输入维度一致）。I_XT 现在存 gap_trail，I_XL 存 gap_lead（均为有界相对量）。
OBS_NAMES = ["x_e", "v_e", "l_e", "gap_trail", "v_trail", "gap_lead", "v_lead", "merge_intent"]
OBS_DIM = len(OBS_NAMES)
ACT_DIM = 1

I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT = range(OBS_DIM)

DT = 0.2
TAILGATE_M = 3.0
APPROACH_M = 10.0          # 自车距 gap 后方多远开始算"并线意图"
VMAX = 25.0
MERGE_DWELL = 3            # 连续处于安全 gap 的步数才判定合并完成
CROWD_DWELL = 4            # 连续"贴尾"步数判定为切入过近（失败）


@dataclass
class InitCondition:
    """独立车辆初始状态（§7.4/§8.4 情境分层变量）。"""
    initial_gap: float = 18.0        # x_trail 初始位置（gap 后端）
    relative_speed: float = -2.0     # v_e - v_trail
    main_speed: float = 14.0         # 主路车速度
    seed: int = 0


class RampMergeEnv:
    def __init__(self, tailgate_m: float = TAILGATE_M, max_steps: int = 150):
        self.tailgate_m = tailgate_m
        self.max_steps = max_steps
        self.regime = "A"
        self.t = 0
        self.state = np.zeros(OBS_DIM)
        self._safe_steps = 0     # 连续处于安全 gap 的步数（合并完成需要 dwell）
        self._crowd_steps = 0    # 连续"贴尾"的步数（合并意图下距 trailing 过近）

    # ---- 观测（ego 相对坐标）----
    @staticmethod
    def _obs(x_e: float, v_e: float, l_e: float, x_t: float, v_t: float,
             x_l: float, v_l: float, intent: float) -> np.ndarray:
        return np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent],
                        dtype=np.float64)

    # ---- 环境接口 ----
    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        self.regime = regime
        init = init or InitCondition()
        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        x_trail = init.initial_gap
        x_lead = init.initial_gap + 20.0          # gap 前后车纵向间距 20m
        v_trail = init.main_speed
        v_lead = init.main_speed
        v_e = max(0.0, v_trail + init.relative_speed)
        x_e = 0.0
        self.state = self._obs(x_e, v_e, 0.0, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent()
        return self.state.copy()

    def step(self, action: float) -> tuple[np.ndarray, bool, dict]:
        """action = 自车纵向加速度（m/s^2）。返回 (obs, done, info)。"""
        s = self.state
        a_e = float(action)
        # 从相对观测反演绝对位置
        x_e = s[I_XE]; v_e = s[I_VE]; l_e = s[I_LE]
        x_trail = x_e - s[I_XT]; v_trail = s[I_VT]
        x_lead = x_e + s[I_XL]; v_lead = s[I_VL]
        intent = s[I_INTENT]

        # 自车
        v_e = np.clip(v_e + a_e * DT, 0.0, VMAX)
        x_e = x_e + v_e * DT

        # 主路车（跟驰 + 让行，见 regimes.main_lane_accel）
        gap_to_ego = x_e - x_trail
        a_trail = regimes.main_lane_accel(self.regime, gap_to_ego, intent,
                                          headway_to_front=x_lead - x_trail,
                                          speed=v_trail)
        v_trail = np.clip(v_trail + a_trail * DT, 0.0, VMAX)
        x_trail = x_trail + v_trail * DT

        # leading 巡航（两情境一致）
        v_lead = np.clip(v_lead + 0.3 * (regimes.REGIMES[self.regime].desired_speed - v_lead) * DT,
                         0.0, VMAX)
        x_lead = x_lead + v_lead * DT

        self.state = self._obs(x_e, v_e, l_e, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent()
        self.t += 1

        gap = x_e - x_trail
        gap_lead = x_lead - x_e
        info = {"regime": self.regime, "collision": False, "tailgate": False,
                "merged": False, "timeout": False, "gap": gap}

        speed_ok = 0.6 * v_trail <= v_e <= 1.5 * v_trail

        # 合并完成（成功）：连续 dwell 步处于安全 gap（前距 trailing ≥ tailgate、后距 leading ≥ tailgate）
        safe = (gap >= self.tailgate_m) and (gap_lead >= self.tailgate_m) and speed_ok and (intent > 0.5)
        self._safe_steps = self._safe_steps + 1 if safe else 0

        # 贴尾（失败）：有并线意图时，长期处于"越过 trailing 但距其 < tailgate"的拥挤带
        crowd = (0.0 <= gap < self.tailgate_m) and (intent > 0.5)
        self._crowd_steps = self._crowd_steps + 1 if crowd else 0

        if self._safe_steps >= MERGE_DWELL and self.state[I_LE] < 1.0:
            self.state[I_LE] = 1.0
            info["merged"] = True
        elif self._crowd_steps >= CROWD_DWELL:
            info["tailgate"] = True          # 挤入过近，未形成安全间隙
        elif x_e >= x_lead - 0.5:
            info["collision"] = True         # 追尾 leading（冲过头）
        if self.t >= self.max_steps:
            info["timeout"] = True

        done = info["merged"] or info["collision"] or info["tailgate"] or info["timeout"]
        return self.state.copy(), done, info

    def _update_intent(self) -> None:
        s = self.state
        # 自车接近 gap 后端且尚未合并 → 并线意图（gap_trail = x_e - x_trail；接近 = trailing 领先自车 < APPROACH_M）
        self.state[I_INTENT] = 1.0 if (s[I_LE] < 1.0 and (-s[I_XT]) < APPROACH_M) else 0.0

    def set_state(self, state: np.ndarray, regime: str, t: int = 0) -> None:
        """直接设定状态（供 §8.3 反事实分支审计：从同一真实历史/状态出发）。"""
        self.state = np.asarray(state, dtype=np.float64).copy()
        self.regime = regime
        self.t = t
        self._update_intent()

    # ---- 开发辅助：验证"响应取决于自车行为"（§7.3）----
    @staticmethod
    def response_differs(regime: str, init: InitCondition,
                         actions: tuple[float, float], n_steps: int = 40) -> bool:
        """同一初始状态施加不同可执行自车动作，他车轨迹是否确实不同。"""
        trajs = []
        for a in actions:
            env = RampMergeEnv()
            env.reset(regime, init)
            xs = []
            for _ in range(n_steps):
                _, done, _ = env.step(a)
                xs.append(env.state[I_VT])   # trail 速度轨迹（自车动作不同 → 让行响应不同）
                if done:
                    break
            trajs.append(np.array(xs))
        # 不同动作可能导致 episode 提前结束 → 比较公共前缀
        min_len = min(len(t) for t in trajs)
        return bool(np.max(np.abs(trajs[0][:min_len] - trajs[1][:min_len])) > 1e-3)


def collection_policy(obs: np.ndarray, rng: np.random.Generator) -> float:
    """独立于学习型 WM 的采集策略：覆盖等待/缓行/并入（§7.7）。只依赖当前+过去可见信息。

    obs[I_XT] = gap_trail = x_e − x_trail（>0 自车在前，间隙充足可并入）。
    """
    gap = obs[I_XT]        # gap_trail = x_e − x_trail（>0 自车在前）
    intent = obs[I_INTENT]
    if intent > 0.5:
        # 自车落后 trailing 太远 → 加速接近；否则缓行等待 trailing 让行（A）让出间隙
        if gap < -2.5 * TAILGATE_M:
            return float(rng.choice([1.0, 1.5]))
        return float(rng.choice([0.0, 0.3]))      # 缓行等待
    return float(rng.choice([0.5, 1.0, 1.5]))     # 接近
