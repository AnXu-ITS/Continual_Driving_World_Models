"""SUMO + TraCI 反应式匝道并线场景（生产实现，含 §9 两项审计）。

实现要点（§1 / §7.3 / §9）：
- 固定匝道并线几何（单车道高速 + 一条并入匝道），见 `config/sumo/`。
- 只改一项机制：主路车（trailing）对自车并线意图的响应规律——
    A（yield）在可行范围内减速让出间隙；B（no-yield）保持行驶不主动让出同样间隙。
    两者复用 `regimes.main_lane_accel`（与 toy_env 同一函数），保留相同车辆物理、跟驰/安全
    规则、交通规模、任务目标；B 不会故意撞击自车（安全层见下）。
- 响应取决于自车当前位置/相对运动/并线行为，经 TraCI 动态设速度实现（非固定日志轨迹）。
- §9.1 安全层兜底审计：记录规划请求 vs 实际执行动作、命令被约束/拒绝、碰撞、teleport/removal；
    所有受控车辆使用**固定** car-following 安全参数 + 固定 speed mode（A/B 一致）。
- §9.2 replay-to-branch：SUMO `saveState` 不保存随机数与部分跟驰/换道内部状态，故优先
    "从 episode 起点重放相同观测/动作前缀到分叉点"（固定输入文件 + `--random false` + 固定
    seed + 管理 Python RNG），并提供 `check_reproducibility()`（相同前缀 + 相同命令 → 结果一致）。

依赖：SUMO 1.18+ 与 traci Python 包。traci 未安装时模块仍可 import（graceful），实例化/使用时抛清晰
RuntimeError（不静默退回 toy env）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import regimes
from .toy_env import (
    OBS_NAMES,
    OBS_DIM,
    ACT_DIM,
    I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT,
    InitCondition,
    TAILGATE_M, APPROACH_M, VMAX, MERGE_DWELL, CROWD_DWELL, DT,
)

try:
    import traci  # type: ignore
    HAVE_SUMO = True
except Exception as _e:  # pragma: no cover
    traci = None
    HAVE_SUMO = False
    _SUMO_ERR = _e


# ---- 场景常量（与 config/sumo/generate_sumo_network.py 保持一致）----
MAIN_IN = "main_in"
MAIN_OUT = "main_out"
RAMP = "ramp"
JUNCTION = "J"
EGO = "ego"
TRAIL = "trail"
LEAD = "lead"
BG_PREFIX = "bg"

TYPE_EGO = "managed"     # 自车 vType（受控，固定跟驰/安全参数）
TYPE_BG = "background"   # 主路/环境车 vType

ROUTE_EGO = "ego_route"    # ramp -> main_out
ROUTE_MAIN = "main_route"  # main_in -> main_out
ROUTE_AHEAD = "ahead_route"  # main_out（置于 lead 前方的环境车）

# 主路车初始纵向位置（main_in 为水平直线，车道坐标 = 全局 x）与 lead/trail 间距
# LEAD_GAP 取 32m：略大于 regimes 均衡 headway（1.6*15+4 = 28m），使 trailing 不显著追近 leading，
# 而换道安全间隙（0.5*15+1 = 8.5m 物理 → 纵向 ≈13.5m）允许自车在 ~28-32m 间隙内安全并线。
TRAIL_POS = 180.0
LEAD_GAP = 32.0

# 物理上界（安全层：固定，A/B 一致；与 vType accel/decel 对齐）
EGO_MAX_ACCEL = 2.6
EGO_MAX_DECEL = 4.5
LEAD_MAX_ACCEL = 2.0
LEAD_MAX_DECEL = 3.0

# TraCI speed mode（固定安全层，所有受控车辆 + A/B 一致）：
#   bit0(1) 尊重安全速度（防追尾/防撞击）
#   bit1(2) 尊重最大加速度
#   bit2(4) 尊重最大减速度
#   bit3(8) 尊重路口路权
SAFE_SPEED_MODE = 0b1111  # = 15

# TraCI lane-change mode（自车专用）：使自车能经 `changeLane` 从加速车道(lane1)并到主线(lane0)。
#
# 位定义（SUMO 1.27.1 `docs/userdoc/TraCI/Change_Vehicle_State.html`，bit0 = 最低位）：
#   bit1,bit0  strategic（00 禁止 / 01 与 TraCI 不冲突时 / 10 覆盖 TraCI）
#   bit3,bit2  cooperative（同上）
#   bit5,bit4  speed gain（同上）
#   bit7,bit6  right drive（同上）
#   bit9,bit8  执行外部 TraCI 换道请求时对其他车的处理：
#               00 = 不尊重其他车、自适应速度以满足请求
#               01 = 避免即时碰撞、自适应速度（=256，官方"collision avoidance"）
#               10 = 尊重他车速度/制动间隙、自适应速度（=512，官方"collision avoidance + safety-gap enforcement"）
#               11 = 尊重他车速度/制动间隙、不做速度自适应
#   bit11,bit10 sublane（00 禁止 / 01 不冲突时 / 10 覆盖 TraCI）
#
# Historical default 256 avoids immediate collisions; 512 additionally enforces safety gaps.
# Development observations in one geometry do not establish universal infeasibility of 512.
# Runtime lane_change_mode is explicit and logged per episode.
LC_BIT_AVOID_COLLISION = 1 << 8   # 256
LC_BIT_RESPECT_GAPS = 1 << 9      # 512
LC_MODE_EGO = LC_BIT_AVOID_COLLISION

# 换道安全门（纵向 gap 阈值，m）：自车在 trailing/leading 两侧都需 ≥ 该纵向间隙才发起换道。
# = Krauss 物理安全间隙 (v*tau+minGap ≈ 15*0.5+1 = 8.5m) + 车长 5m ≈ 13.5m，取 14m。
LC_SAFE_GAP = 14.0

# 判断 SUMO 是否进一步约束命令的加速度容差（m/s^2）
ACCEL_TOL = 0.15

# 环境车布点（固定、A/B 一致，保证交通规模相同且不影响合流窗口）
BG_BEHIND_SPACING = 80.0   # trail 后方的环境车间距
BG_AHEAD_SPACING = 120.0   # lead 前方（main_out）的环境车间距


@dataclass
class SafetyAudit:
    """§9.1 安全层兜底记录（预定义判据，不按结果改变）。"""
    plan_requests: int = 0           # 规划器请求次数（= step 调用次数）
    executed_as_planned: int = 0     # 实际执行 == 规划请求（在容差内）
    commands_constrained: int = 0    # 命令被本安全层裁剪或 SUMO 安全/路权/加速度上限约束
    commands_rejected: int = 0       # 命令被拒绝（自车已不存在等）
    collisions: int = 0              # 碰撞次数
    teleports_or_removals: int = 0   # teleport / 异常移除次数
    accel_residuals: list = field(default_factory=list)   # 每步 a_actual − a_req

    @property
    def override_rate(self) -> float:
        """安全层介入比例：1 - 按计划执行比例。"""
        return 1.0 - self.executed_as_planned / max(1, self.plan_requests)

    @property
    def mean_abs_accel_residual(self) -> float:
        """请求 vs 实际加速度的平均绝对残差（m/s^2）。"""
        if not self.accel_residuals:
            return float("nan")
        return float(np.mean(np.abs(np.asarray(self.accel_residuals))))

    @property
    def max_abs_accel_residual(self) -> float:
        if not self.accel_residuals:
            return float("nan")
        return float(np.max(np.abs(np.asarray(self.accel_residuals))))


def default_config_dir() -> Path:
    """Experiment/config/sumo 绝对路径。"""
    return Path(__file__).resolve().parents[2] / "config" / "sumo"


class SumoRampMerge:
    """SUMO 版匝道并线场景。接口与 `toy_env.RampMergeEnv` 对齐（obs 维度/语义一致）。

    未安装 SUMO/traci 时：模块可 import，但实例化抛 RuntimeError（不静默退回 toy env）。
    """

    _instance_counter = 0

    def __init__(
        self,
        net_file: str | Path,
        route_file: str | Path,
        sumocfg_file: str | Path | None = None,
        regime: str = "A",
        sumo_binary: str = "sumo",
        step_length: float = DT,
        tailgate_m: float = TAILGATE_M,
        max_steps: int = 150,
        seed: int = 0,
        n_bg_behind: int = 2,
        n_bg_ahead: int = 1,
        lead_gap: float = LEAD_GAP,
        lane_change_mode: int = LC_MODE_EGO,
    ):
        if not HAVE_SUMO:
            raise RuntimeError(
                f"需要 SUMO/traci 才能实例化 SumoRampMerge：{_SUMO_ERR}。"
                f"（toy env 无需 SUMO；请确认已 `pip install traci` 或设置 SUMO_HOME）"
            )
        self.net_file = Path(net_file)
        self.route_file = Path(route_file)
        self.sumocfg_file = Path(sumocfg_file) if sumocfg_file is not None else self.net_file.parent / "ramp_merge.sumocfg"
        self.regime = regime
        self.sumo_binary = sumo_binary
        self.dt = float(step_length)
        self.tailgate_m = float(tailgate_m)
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.n_bg_behind = int(n_bg_behind)
        self.n_bg_ahead = int(n_bg_ahead)
        self.lead_gap = float(lead_gap)
        self.lane_change_mode = int(lane_change_mode)

        SumoRampMerge._instance_counter += 1
        self._label = f"ramp_merge_{SumoRampMerge._instance_counter}_{id(self)}"
        self._conn = None

        self.audit = SafetyAudit()
        self.state = np.zeros(OBS_DIM, dtype=np.float64)

        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        self._merged_done = False
        self._lc_mode_set = False
        self._traj_actions: List[float] = []

        self._last_regime = regime
        self._last_init = InitCondition()
        self._last_known: dict[str, dict[str, float]] = {}

        # 几何缓存（reset 时从 TraCI 读取）
        self._L_main_in = 0.0
        self._L_main_out = 0.0
        self._L_ramp = 0.0
        self._ramp_x0 = 0.0
        self._ramp_x1 = 0.0
        self._main_out_x0 = 0.0
        self._x_merge = 0.0
        self._x_ego0 = 0.0
        self._known_vehicles: set[str] = set()
        self._base_teleports = 0
        self._base_arrived = 0

    @classmethod
    def from_defaults(cls, regime: str = "A", **kwargs) -> "SumoRampMerge":
        """用 `config/sumo/` 下的默认场景文件构造。"""
        d = default_config_dir()
        return cls(d / "ramp_merge.net.xml", d / "ramp_merge.rou.xml",
                   d / "ramp_merge.sumocfg", regime=regime, **kwargs)

    # ------------------------------------------------------------------ #
    # 生命周期 / 连接管理
    # ------------------------------------------------------------------ #
    def _start(self, seed: int) -> None:
        """启动 SUMO 进程并建立 TraCI 连接（固定输入文件 + 固定 seed + 关闭随机）。"""
        cmd = [
            self.sumo_binary,
            "-c", str(self.sumocfg_file),
            "--step-length", f"{self.dt}",
            "--seed", str(int(seed)),
            "--random", "false",               # 关闭随机 departure（确定性，§9.2）
            "--collision.action", "remove",     # 碰撞后移除车辆（可计数、确定；由审计记录）
            "--no-step-log",                    # 关闭逐帧日志（减少输出）
            "--duration-log.disable", "true",
        ]
        if self._conn is not None:
            traci.switch(self._label)
            self._conn.load(cmd[1:])
            return
        try:
            traci.start(cmd, label=self._label)
        except Exception as e:
            raise RuntimeError(
                f"无法启动 SUMO（{self.sumo_binary}）：{e}。请确认已安装 SUMO 1.18+ 并加入 PATH，"
                f"且场景文件存在（可先运行 config/sumo/generate_sumo_network.py）。"
            ) from e
        traci.switch(self._label)  # 将当前连接切到本实例（支持多实例并行）
        self._conn = traci.getConnection(self._label)

    def _close(self) -> None:
        if not HAVE_SUMO or traci is None:
            return
        try:
            conn = traci.getConnection(self._label)
            if conn is not None:
                conn.close()
        except Exception:
            pass
        self._conn = None

    def close(self) -> None:
        self._close()

    def __del__(self):  # pragma: no cover
        try:
            self._close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # 环境接口（与 toy_env.RampMergeEnv 对齐）
    # ------------------------------------------------------------------ #
    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        """启动新 episode。返回 obs（8 维，语义同 toy_env）。"""
        if not HAVE_SUMO:
            raise RuntimeError(f"需要 SUMO/traci：{_SUMO_ERR}")
        if regime not in ("A", "B"):
            raise ValueError(f"regime 必须是 'A' 或 'B'，收到 {regime!r}")
        init = init or InitCondition()
        self.regime = regime
        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        self._merged_done = False
        self._lc_mode_set = False
        self._traj_actions = []
        self._last_regime = regime
        self._last_init = init
        self.audit = SafetyAudit()
        self._last_known = {v: {"x": 0.0, "v": 0.0} for v in (EGO, TRAIL, LEAD)}

        self._start(seed=int(init.seed))
        self._cache_geometry()   # 网络在连接建立后即可查询（无需先 step）
        self._add_vehicles()
        traci.simulationStep()   # 让所有 "now" 车辆离场（departSpeed=0，位置正确）
        self._set_initial_speeds()

        self._x_ego0 = float(traci.vehicle.getPosition(EGO)[0])
        self._baseline_audit()
        return self._read_obs()

    def step(self, action) -> Tuple[np.ndarray, bool, dict]:
        """执行一步。action = 自车纵向加速度（m/s^2）。返回 (obs, done, info)。"""
        traci.switch(self._label)
        if self._conn is None or not traci.isLoaded():
            raise RuntimeError("SumoRampMerge.step 需先 reset()")

        a_req = float(action)
        self.audit.plan_requests += 1

        # 1) 读当前自车速度（命令前），用于审计"实际执行"
        ego_alive = EGO in traci.vehicle.getIDList()
        v_before = float(traci.vehicle.getSpeed(EGO)) if ego_alive else self._last_known[EGO]["v"]

        # 2) 安全层：固定物理约束（A/B 一致）——把加速度裁剪到物理上界
        a_safe = float(np.clip(a_req, -EGO_MAX_DECEL, EGO_MAX_ACCEL))
        v_target = float(np.clip(v_before + a_safe * self.dt, 0.0, VMAX))

        if not ego_alive:
            self.audit.commands_rejected += 1
        else:
            # 意图：经 TraCI 设置自车速度命令；speed mode 固定（安全速度/加速度/减速度/路权）
            traci.vehicle.setSpeedMode(EGO, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(EGO, v_target)

        # 3) 他车响应（只改一项机制：regime 经 regimes.main_lane_accel 生效；lead 巡航一致）
        self._apply_traffic_response()

        # 3.5) 自车并线请求：在加速车道（main_out lane 1）时经 TraCI 请求换到主线 lane 0；
        #       SUMO 换道安全模型根据 trailing（lane 0）让行与否决定是否放行（§7.3 反应式）。
        self._attempt_lane_change()

        # 4) 推进一个仿真步
        traci.simulationStep()

        # 5) 读回自车速度 → 计算实际加速度，判定命令是否被约束/按计划执行
        v_after = float(traci.vehicle.getSpeed(EGO)) if EGO in traci.vehicle.getIDList() else v_before
        a_actual = (v_after - v_before) / self.dt
        self.audit.accel_residuals.append(float(a_actual - a_req))

        if ego_alive:
            if abs(a_req - a_safe) > 1e-6:
                self.audit.commands_constrained += 1   # 被本安全层裁剪
            elif abs(a_actual - a_safe) > ACCEL_TOL:
                self.audit.commands_constrained += 1   # 被 SUMO 安全/路权/加速度上限约束
            else:
                self.audit.executed_as_planned += 1

        # 6) 碰撞 / teleport / 异常移除 审计
        self._audit_physics()

        # 7) 观测 + 终止判定
        obs = self._read_obs()
        self.t += 1
        info = self._termination(obs)
        info.update(action_requested=a_req, action_actual=a_actual,
                    action_residual=a_actual - a_req, lane_change_mode=self.lane_change_mode,
                    gap_definition="longitudinal_position_difference")
        self._traj_actions.append(a_req)
        return obs, info["done"], info

    def set_state(self, state: np.ndarray, regime: str, t: int = 0) -> None:
        """从给定状态出发（§8.3 反事实分支审计）。

        注意：SUMO 状态不可完整恢复（§9.2），这里用 `moveTo` 把 ego/trail/lead 摆回 `state`
        编码的位置/速度（近似起点；首选应使用 `replay_to_branch`）。摆位 teleport 不计入安全审计。
        """
        if not HAVE_SUMO:
            raise RuntimeError(f"需要 SUMO/traci：{_SUMO_ERR}")
        traci.switch(self._label)
        if self._conn is None or not traci.isLoaded():
            raise RuntimeError("set_state 需先 reset()（SUMO 连接未激活）")

        s = np.asarray(state, dtype=np.float64)
        self.regime = regime
        self.t = int(t)
        self._safe_steps = 0
        self._crowd_steps = 0
        self._merged_done = bool(s[I_LE] >= 1.0)

        # 自愈：若核心车辆因碰撞被 SUMO 移除（`--collision.action remove`），重建干净进程再摆位。
        # 相对位置由 moveTo 保持，重建进程只保证背景车一致。
        if not {EGO, TRAIL, LEAD} <= set(traci.vehicle.getIDList()):
            self.reset(regime, self._last_init)

        self._place_ego_at_x(float(s[I_XE]) + self._x_ego0, float(s[I_VE]), on_main=bool(s[I_LE] >= 1.0))
        # ego 相对观测反演：I_XT=gap_trail(x_e−x_trail)，I_XL=gap_lead(x_lead−x_e)
        x_e_g = float(s[I_XE]) + self._x_ego0
        x_trail = x_e_g - float(s[I_XT])
        self._place_main_at_x(TRAIL, x_trail, float(s[I_VT]))
        self._place_main_at_x(LEAD, x_e_g + float(s[I_XL]), float(s[I_VL]))
        # 背景车（trail 后方）一并摆回与 trail 一致的位置，避免反事实分支之间背景漂移
        # 导致 bg_behind 追尾 trail 的伪碰撞（背景车是交通密度，不参与 ego-trail-lead 交互）。
        for i in range(self.n_bg_behind):
            vid = f"{BG_PREFIX}_behind_{i}"
            if vid in self._known_vehicles:
                self._place_main_at_x(vid, x_trail - BG_BEHIND_SPACING * (i + 1), float(s[I_VT]))

        self._baseline_audit()  # 分支摆位 teleport 不计入安全 teleport
        self.state = self._read_obs()

    # ------------------------------------------------------------------ #
    # §9.2 replay-to-branch / 可复现性
    # ------------------------------------------------------------------ #
    def replay_to_branch(self, prefix: Sequence, branch_point: int) -> "SumoRampMerge":
        """从 episode 起点重放相同动作前缀到分叉时刻（§9.2）。

        - prefix：原 episode 的动作序列（list of float），或 (obs, action) 二元组序列。
        - branch_point：重放步数（前缀长度）。
        - 返回 self（已位于分叉点，可直接施加"不同命令"做反事实分支）。
        """
        actions = self._coerce_prefix(prefix)
        self.reset(self._last_regime, self._last_init)
        for a in actions[: int(branch_point)]:
            self.step(a)
        return self

    def check_reproducibility(self, prefix: Optional[Sequence] = None, n_repeats: int = 2) -> bool:
        """§9.2 可复现性 gate：相同前缀 + 相同命令 → 结果必须一致。

        对同一实例做两次"reset → 重放同一动作前缀"，比较观测轨迹是否逐点一致。
        （确定性依赖：固定输入文件 + `--random false` + 固定 seed + vType `sigma=0` + 无 Python 随机。）
        """
        actions = self._coerce_prefix(prefix if prefix is not None else self._traj_actions)
        if not actions:
            raise RuntimeError("check_reproducibility 需要非空前缀（或先运行一个 episode）")
        trajs: List[np.ndarray] = []
        for _ in range(max(2, int(n_repeats))):
            self.reset(self._last_regime, self._last_init)
            xs = []
            for a in actions:
                self.step(a)
                xs.append(self.state.copy())
            trajs.append(np.array(xs))
        ref = trajs[0]
        self._repro_max_diff = float(max(np.max(np.abs(ref - t)) for t in trajs[1:]))
        return bool(np.allclose(ref, trajs[1], atol=1e-6))

    def verify_safety_modes(self) -> dict:
        """§9.1 位定义核验：读回自车实际 lane-change / speed mode，逐位解释。"""
        if not HAVE_SUMO or self._conn is None:
            raise RuntimeError("verify_safety_modes 需先 reset()（SUMO 连接未激活）")
        traci.switch(self._label)
        lcm = int(traci.vehicle.getLaneChangeMode(EGO))
        sm = int(traci.vehicle.getSpeedMode(EGO))
        return {
            "lane_change_mode": lcm,
            "matches_lc_mode_ego": bool(lcm == self.lane_change_mode),
            "lc_bits": {
                "strategic": (lcm >> 0) & 0b11,
                "cooperative": (lcm >> 2) & 0b11,
                "speed_gain": (lcm >> 4) & 0b11,
                "right_drive": (lcm >> 6) & 0b11,
                "respect_others_on_traci": (lcm >> 8) & 0b11,   # 00/01/10/11
                "sublane": (lcm >> 10) & 0b11,
            },
            "speed_mode": sm,
            "speed_mode_safe_speed": bool(sm & 1),
            "speed_mode_max_accel": bool(sm & 2),
            "speed_mode_max_decel": bool(sm & 4),
            "speed_mode_right_of_way": bool(sm & 8),
        }

    # ------------------------------------------------------------------ #
    # 开发辅助：验证"响应取决于自车行为"（§7.3）
    # ------------------------------------------------------------------ #
    def response_differs(self, regime: str, init: InitCondition, actions: Tuple[float, float],
                         n_steps: int = 40) -> bool:
        """同一初始状态施加不同可执行自车动作，他车（trail）轨迹是否确实不同。"""
        trajs = []
        for a in actions:
            self.reset(regime, init)
            xs = []
            for _ in range(n_steps):
                _, done, _ = self.step(a)
                xs.append(self.state[I_VT])   # trail 速度轨迹（自车动作不同 → 让行响应不同）
                if done:
                    break
            trajs.append(np.array(xs))
        min_len = min(len(t) for t in trajs)
        return bool(np.max(np.abs(trajs[0][:min_len] - trajs[1][:min_len])) > 1e-3)

    # ------------------------------------------------------------------ #
    # 内部：车辆布置 / 几何 / 观测
    # ------------------------------------------------------------------ #
    def _add_vehicles(self) -> None:
        """用 TraCI 加入全部车辆（`departPos` 指定初始位置，初始速度在 `_set_initial_speeds` 注入）。

        注意：SUMO 对"同一时刻 + 同一 edge + 非零 `departSpeed`"的多车插入只会放行第一辆，
        因此这里统一 `departSpeed="0"` 离场（位置正确），随后用 `setPreviousSpeed`+`setSpeed`
        注入初始速度（`setPreviousSpeed` 使 `getSpeed` 立即可见，见测试验证）。
        """
        v_trail = float(self._last_init.main_speed)
        v_lead = float(self._last_init.main_speed)
        v_ego = float(max(0.0, v_trail + self._last_init.relative_speed))

        trail_x = float(TRAIL_POS)                 # main_in 水平 → 车道坐标 = 全局 x
        lead_x = float(TRAIL_POS + self.lead_gap)
        ego_x = trail_x - float(self._last_init.initial_gap)

        # ego 在匝道：把目标纵向 x 映射到匝道车道坐标（几何已在 _cache_geometry 读取）
        ego_pos = self._ramp_pos_for_x(ego_x)

        # (vid, typeID, route, 离场位置, 目标初始速度)
        specs = [
            (EGO, TYPE_EGO, ROUTE_EGO, ego_pos, v_ego),
            (TRAIL, TYPE_BG, ROUTE_MAIN, trail_x, v_trail),
            (LEAD, TYPE_BG, ROUTE_MAIN, lead_x, v_lead),
        ]
        for i in range(self.n_bg_behind):
            px = trail_x - BG_BEHIND_SPACING * (i + 1)
            if px > 2.0:
                specs.append((f"{BG_PREFIX}_behind_{i}", TYPE_BG, ROUTE_MAIN, px, v_trail))
        for i in range(self.n_bg_ahead):
            specs.append((f"{BG_PREFIX}_ahead_{i}", TYPE_BG, ROUTE_AHEAD,
                          BG_AHEAD_SPACING * (i + 1), v_trail))

        self._spec_speeds: dict[str, float] = {}
        self._known_vehicles = set()
        for vid, typeID, route, pos, spd in specs:
            # 意图：`departPos` 给定初始位置（`departSpeed="0"` 保证同边多车全部插入）
            traci.vehicle.add(
                vid, route, typeID=typeID, depart="now", departLane="0",
                departPos=str(float(pos)), departSpeed="0",
            )
            self._spec_speeds[vid] = float(spd)
            self._known_vehicles.add(vid)

    def _set_initial_speeds(self) -> None:
        """注入初始速度：`setPreviousSpeed` 使当前速度立即可见，`setSpeed` 让下一步按该速度运动。"""
        for vid, spd in self._spec_speeds.items():
            traci.vehicle.setSpeedMode(vid, SAFE_SPEED_MODE)
            traci.vehicle.setPreviousSpeed(vid, float(spd))
            traci.vehicle.setSpeed(vid, float(spd))
        # 自车换道模式在 reset 时一次性冻结为 LC_MODE_EGO（禁用自主换道 + TraCI 请求尊重安全间隙），
        # 避免"直到首次发起请求才设置"造成的模式不确定性。
        traci.vehicle.setLaneChangeMode(EGO, self.lane_change_mode)
        self._lc_mode_set = True

    def _cache_geometry(self) -> None:
        """从 TraCI 读取真实几何（长度/坐标），保证坐标映射与 netconvert 输出一致。"""
        self._L_main_in = float(traci.lane.getLength(f"{MAIN_IN}_0"))
        self._L_main_out = float(traci.lane.getLength(f"{MAIN_OUT}_0"))
        self._L_ramp = float(traci.lane.getLength(f"{RAMP}_0"))
        ramp_shape = traci.lane.getShape(f"{RAMP}_0")
        self._ramp_x0 = float(ramp_shape[0][0])
        self._ramp_x1 = float(ramp_shape[-1][0])
        main_out_shape = traci.lane.getShape(f"{MAIN_OUT}_0")
        self._main_out_x0 = float(main_out_shape[0][0])
        self._x_merge = float(traci.junction.getPosition(JUNCTION)[0])

    def _x_abs(self, veh: str) -> float:
        """车辆纵向坐标 = 全局 x（主线沿 +x；匝道 x 分量即纵向投影，跨边连续无跳变）。"""
        return float(traci.vehicle.getPosition(veh)[0])

    def _x_safe(self, veh: str) -> float:
        if veh in traci.vehicle.getIDList():
            x = self._x_abs(veh)
            self._last_known[veh]["x"] = x
            return x
        return self._last_known[veh]["x"]

    def _v_safe(self, veh: str) -> float:
        if veh in traci.vehicle.getIDList():
            v = float(traci.vehicle.getSpeed(veh))
            self._last_known[veh]["v"] = v
            return v
        return self._last_known[veh]["v"]

    def _ego_on_main(self) -> bool:
        """自车是否已在主线（main_out 的 lane 0；lane 1 为加速车道，尚未并线）。"""
        return (EGO in traci.vehicle.getIDList()
                and traci.vehicle.getRoadID(EGO) == MAIN_OUT
                and traci.vehicle.getLaneIndex(EGO) == 0)

    def _merge_intent(self, x_e: float, x_trail: float, l_e: float) -> float:
        """并线意图：自车尚未上主线、且距 trailing 后方 APPROACH_M 内（镜像 toy_env._update_intent）。"""
        return 1.0 if (l_e < 1.0 and (x_trail - x_e) < APPROACH_M) else 0.0

    def _read_obs(self) -> np.ndarray:
        x_e = self._x_safe(EGO) - self._x_ego0
        x_t = self._x_safe(TRAIL) - self._x_ego0
        x_l = self._x_safe(LEAD) - self._x_ego0
        v_e = self._v_safe(EGO)
        v_t = self._v_safe(TRAIL)
        v_l = self._v_safe(LEAD)
        l_e = 1.0 if self._ego_on_main() else 0.0
        intent = self._merge_intent(x_e, x_t, l_e)
        # ego 相对坐标：I_XT=gap_trail(x_e−x_trail)，I_XL=gap_lead(x_l−x_e)，均为有界量
        self.state = np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent],
                              dtype=np.float64)
        return self.state.copy()

    def _apply_traffic_response(self) -> None:
        """他车纵向响应（经 TraCI 动态设速度）。只改一项机制：trailing 的让行项（regime）。"""
        x_e = self._x_safe(EGO)
        x_t = self._x_safe(TRAIL)
        x_l = self._x_safe(LEAD)
        v_t = self._v_safe(TRAIL)
        v_l = self._v_safe(LEAD)
        l_e = 1.0 if self._ego_on_main() else 0.0
        intent = self._merge_intent(x_e, x_t, l_e)

        gap_to_ego = x_e - x_t            # 自车相对 trailing 纵向位置（>0 表示自车在前）
        headway_to_front = x_l - x_t      # trailing 与 leading 间距
        a_trail = regimes.main_lane_accel(self.regime, gap_to_ego, intent, headway_to_front, v_t)

        # leading 巡航（两情境一致，镜像 toy_env）
        a_lead = float(np.clip(0.3 * (regimes.REGIMES[self.regime].desired_speed - v_l),
                               -LEAD_MAX_DECEL, LEAD_MAX_ACCEL))

        # 意图：setSpeed + 固定 speed mode（安全速度/加速度/减速度/路权）；setSpeed 在 bit1/bit2 下
        # 平滑逼近目标速度（受最大加/减速度约束），bit0 保证不追尾（B 也不会故意撞击自车）。
        # 注意：trail/lead 可能已正常到达终点被移除，需先判断是否仍在网络中。
        if TRAIL in traci.vehicle.getIDList():
            traci.vehicle.setSpeedMode(TRAIL, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(TRAIL, float(np.clip(v_t + a_trail * self.dt, 0.0, VMAX)))
        if LEAD in traci.vehicle.getIDList():
            traci.vehicle.setSpeedMode(LEAD, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(LEAD, float(np.clip(v_l + a_lead * self.dt, 0.0, VMAX)))

    def _attempt_lane_change(self) -> None:
        """自车并线：在加速车道（main_out lane 1）上请求换到主线 lane 0。

        - 安全门（镜像 toy 的"安全间隙才并入"）：仅当自车在 trailing/leading 两侧纵向间隙都
          ≥ LC_SAFE_GAP 时才发起 `changeLane`。trailing 让行（A）→ 间隙打开 → 发起并线；
          不让行（B）→ 间隙不足 → 等待。
        - lane-change mode 设一次（LC_MODE_EGO，清掉 sublane bit 使离散换道可用），之后每步仅在
          安全门通过时重复发起 `changeLane`（重复 `setLaneChangeMode` 会重置待处理请求，故不每步设）。
        """
        if EGO not in traci.vehicle.getIDList():
            return
        if traci.vehicle.getRoadID(EGO) != MAIN_OUT or traci.vehicle.getLaneIndex(EGO) != 1:
            return
        x_e = self._x_safe(EGO)
        x_t = self._x_safe(TRAIL)
        x_l = self._x_safe(LEAD)
        if (x_e - x_t) < LC_SAFE_GAP or (x_l - x_e) < LC_SAFE_GAP:
            return  # 间隙不足，等待 trailing 让行（A）或持续等待（B）
        traci.vehicle.changeLane(EGO, 0, 100.0)  # 请求并到 lane 0，成功后保持 100s

    def _audit_physics(self) -> None:
        """§9.1：碰撞 / teleport / 异常移除 计数。"""
        self._collision_now = False

        # 碰撞：当前重叠车辆数 + 上一步碰撞事件列表（两种信号取并集，兼容版本差异）
        n_col = 0
        try:
            n_col = max(n_col, int(traci.simulation.getCollidingVehiclesNumber()))
        except Exception:
            pass
        try:
            cols = traci.simulation.getCollisions()
            n_col = max(n_col, len(cols))
        except Exception:
            pass
        self._collision_now = n_col > 0
        if self._collision_now:
            self.audit.collisions += 1

        # TraCI event lists/counts describe the last simulation step, not cumulative totals.
        self._abnormal_now = False
        try:
            tp = int(traci.simulation.getStartingTeleportNumber())
        except Exception:
            tp = 0
        self.audit.teleports_or_removals += tp

        # 异常移除：已知车辆消失、且不是"正常到达终点"
        cur = set(traci.vehicle.getIDList())
        gone = self._known_vehicles - cur
        if gone:
            try:
                arrived_ids = set(traci.simulation.getArrivedIDList())
            except Exception:
                arrived_ids = set()
            abnormal_ids = gone - arrived_ids
            abnormal = len(abnormal_ids)
            self._abnormal_now = EGO in abnormal_ids
            if abnormal > 0:
                self.audit.teleports_or_removals += abnormal
            self._known_vehicles = cur

    def _baseline_audit(self) -> None:
        """reset 后记录 teleport/arrived 累计计数基线，使审计只统计 episode 内的增量。"""
        try:
            self._base_teleports = (int(traci.simulation.getStartingTeleportNumber())
                                    + int(traci.simulation.getEndingTeleportNumber()))
        except Exception:
            self._base_teleports = 0
        try:
            self._base_arrived = int(traci.simulation.getArrivedNumber())
        except Exception:
            self._base_arrived = 0

    def _termination(self, obs: np.ndarray) -> dict:
        # obs 为 ego 相对坐标：obs[I_XT]=gap_trail(x_e−x_t)，obs[I_XL]=gap_lead(x_l−x_e)
        x_e, v_e, l_e, gap_trail, v_t, gap_lead, v_l, intent = obs
        gap = gap_trail
        speed_ok = 0.6 * v_t <= v_e <= 1.5 * v_t

        # 合并完成（成功）：物理上主线 + 前后安全间隙 + 速度合理，连续 MERGE_DWELL 步
        safe = (l_e >= 1.0) and (gap >= self.tailgate_m) and (gap_lead >= self.tailgate_m) and speed_ok
        self._safe_steps = self._safe_steps + 1 if safe else 0

        # 贴尾（失败）：已上主线但距 trailing 过近，连续 CROWD_DWELL 步
        crowd = (l_e >= 1.0) and (0.0 <= gap < self.tailgate_m)
        self._crowd_steps = self._crowd_steps + 1 if crowd else 0

        info = {"regime": self.regime, "collision": False, "tailgate": False,
                "merged": False, "timeout": False, "gap": float(gap)}

        if self._safe_steps >= MERGE_DWELL and not self._merged_done:
            self._merged_done = True
            info["merged"] = True
        elif self._crowd_steps >= CROWD_DWELL:
            info["tailgate"] = True

        ego_gone = EGO not in traci.vehicle.getIDList()
        info["abnormal_removal"] = bool(ego_gone and self._abnormal_now)
        info["normal_arrival"] = bool(ego_gone and not self._abnormal_now)
        if self._collision_now or ((l_e >= 1.0) and gap_lead <= 0.5):
            info["collision"] = True
        if self.t >= self.max_steps:
            info["timeout"] = True

        info["done"] = bool(info["merged"] or info["collision"] or info["tailgate"] or info["timeout"] or ego_gone)
        return info

    # ------------------------------------------------------------------ #
    # set_state 摆位辅助（moveTo 反演坐标）
    # ------------------------------------------------------------------ #
    def _place_ego_at_x(self, x: float, speed: float, on_main: bool) -> None:
        if on_main:
            pos = float(np.clip(x - self._main_out_x0, 0.5, self._L_main_out - 0.5))
            lane = f"{MAIN_OUT}_0"
        else:
            pos = self._ramp_pos_for_x(x)
            lane = f"{RAMP}_0"
        # 意图：moveTo 的第二参数是 **lane ID**（SUMO 1.27）；moveTo 会把速度清零，故随后注入速度
        traci.vehicle.moveTo(EGO, lane, pos)
        traci.vehicle.setSpeedMode(EGO, SAFE_SPEED_MODE)
        traci.vehicle.setPreviousSpeed(EGO, float(np.clip(speed, 0.0, VMAX)))
        traci.vehicle.setSpeed(EGO, float(np.clip(speed, 0.0, VMAX)))

    def _place_main_at_x(self, veh: str, x: float, speed: float) -> None:
        lane, pos = self._main_lane_pos_for_x(x)
        traci.vehicle.moveTo(veh, lane, pos)
        traci.vehicle.setSpeedMode(veh, SAFE_SPEED_MODE)
        traci.vehicle.setPreviousSpeed(veh, float(np.clip(speed, 0.0, VMAX)))
        traci.vehicle.setSpeed(veh, float(np.clip(speed, 0.0, VMAX)))
        self._last_known[veh] = {"x": float(x), "v": float(np.clip(speed, 0.0, VMAX))}

    def _main_lane_pos_for_x(self, x: float) -> Tuple[str, float]:
        """把纵向 x 映射到主线 (laneID, 车道坐标)。"""
        if x <= self._L_main_in:
            return f"{MAIN_IN}_0", float(np.clip(x, 0.5, self._L_main_in - 0.5))
        if x >= self._main_out_x0:
            return f"{MAIN_OUT}_0", float(np.clip(x - self._main_out_x0, 0.5, self._L_main_out - 0.5))
        # 合流点内部区域：就近吸附（主线车几乎不会在决策点处于此区域）
        if x < self._x_merge:
            return f"{MAIN_IN}_0", self._L_main_in - 0.5
        return f"{MAIN_OUT}_0", 0.5

    def _ramp_pos_for_x(self, x: float) -> float:
        frac = (float(x) - self._ramp_x0) / (self._ramp_x1 - self._ramp_x0)
        return float(np.clip(frac, 0.0, 1.0) * self._L_ramp)

    @staticmethod
    def _coerce_prefix(prefix: Sequence) -> List[float]:
        """前缀可能是动作序列，或 (obs, action) 二元组序列 → 取动作。"""
        out: List[float] = []
        for item in prefix:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                out.append(float(item[1]))
            else:
                out.append(float(item))
        return out


def _demo() -> None:  # pragma: no cover - 需 SUMO 环境
    """最小自检（仅在装有 SUMO 时运行）。"""
    from .toy_env import InitCondition
    env = SumoRampMerge.from_defaults(regime="A")
    init = InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0)
    obs = env.reset("A", init)
    print("obs shape:", obs.shape, "obs:", np.round(obs, 2))
    for i in range(10):
        obs, done, info = env.step(1.0)
        print(f"t={env.t} gap={info['gap']:.2f} done={done} { {k: info[k] for k in ('merged','collision','tailgate','timeout')} }")
        if done:
            break
    print("audit:", env.audit)
    env.close()


if __name__ == "__main__":  # pragma: no cover
    if HAVE_SUMO:
        _demo()
    else:
        print(f"未安装 SUMO/traci：{_SUMO_ERR}")
