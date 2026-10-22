"""E4 环境适配层：SUMO 后端 + 开发/测试用确定性 toy 后端。

固定项（协议 §2.1 / 交接 §6.1，A–D 与探针共用，只改他车交互响应参数）
------------------------------------------------------------------
- 道路、vType、交通数量、车辆长度、初态支持范围、目标定义、episode 最大长度、安全模式全部固定。
- `lane_change_mode = 256`（bit9,8 = 01，官方 "collision avoidance"），`dt = 0.2 s`，
  `max_episode_steps = 150`，speed mode = 15（0b1111）。
- 观测 8 维 `[x_e, v_e, l_e, gap_trail, v_trail, gap_lead, v_lead, intent]`，
  `gap_trail = x_ego - x_trail`、`gap_lead = x_lead - x_ego`，沿用**参考点距离**约定
  （不改成保险杠净间距；车长 5 m 不从中扣除）。
- 基线初态支持：`initial_gap ~ U[12,22]`、`relative_speed ~ U[-3,0]`、`main_speed ~ U[12,16]`。
- 只改变 `src/regimes.py` 中的他车交互响应参数。

审计分离（协议 §2.1 末段）
--------------------------
碰撞、贴尾、异常移除、超时、正常到达、合并成功、命令裁剪/拒绝分别计数，互不覆盖：
成功（merged）不掩盖同段其它违例；`collector_cutoff` 由流生成器添加，**本模块永不产生**它，
也永不把超时（时间上限）记为碰撞或任务失败。

TraCI 事实（本机 1.27.1 已核验）
-------------------------------
- `traci.simulationStep` 是**模块级函数**；`traci.simulation.simulationStep` 不存在。
- `traci.start()` 会自行追加 `--remote-port`；再显式传入会报
  "A value for the option 'remote-port' was already set."，故命令行里禁止出现该选项（本模块有断言）。
- `ramp_merge.rou.xml` 只定义 vType 与 route；车辆在运行时用
  `traci.vehicle.add(vid, route, typeID=..., depart="now", departLane="0", departPos=..., departSpeed="0")`
  注入，随后用 `setPreviousSpeed`+`setSpeed` 注入初速（与参考实现一致）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import regimes
from .regimes import E4_ROOT

try:  # pragma: no cover - 取决于本机是否装了 SUMO
    import traci  # type: ignore
    HAVE_SUMO = True
    _SUMO_ERR: Optional[BaseException] = None
except Exception as _e:  # pragma: no cover
    traci = None  # type: ignore
    HAVE_SUMO = False
    _SUMO_ERR = _e


# --------------------------------------------------------------------------- #
# 固定场景常量（镜像 reference/charter_v1/src/env/sumo_scenario.py）
# --------------------------------------------------------------------------- #
OBS_NAMES: Tuple[str, ...] = ("x_e", "v_e", "l_e", "gap_trail", "v_trail",
                              "gap_lead", "v_lead", "merge_intent")
OBS_DIM = len(OBS_NAMES)     # 8
ACT_DIM = 1
I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT = range(OBS_DIM)

DT: float = 0.2
VMAX: float = 25.0
TAILGATE_M: float = 3.0
APPROACH_M: float = regimes.APPROACH_M
MERGE_DWELL: int = 3
CROWD_DWELL: int = 4
MAX_EPISODE_STEPS: int = 150

SAFE_SPEED_MODE: int = 0b1111          # = 15，固定安全层（所有受控车辆 + 全部机制一致）
LC_MODE_EGO: int = 1 << 8              # = 256
LC_SAFE_GAP: float = 14.0
EGO_MAX_ACCEL: float = 2.6
EGO_MAX_DECEL: float = 4.5
LEAD_MAX_ACCEL: float = 2.0
LEAD_MAX_DECEL: float = 3.0
ACCEL_TOL: float = 0.15

MAIN_IN, MAIN_OUT, RAMP, JUNCTION = "main_in", "main_out", "ramp", "J"
EGO, TRAIL, LEAD = "ego", "trail", "lead"
BG_PREFIX = "bg"
TYPE_EGO, TYPE_BG = "managed", "background"
ROUTE_EGO, ROUTE_MAIN, ROUTE_AHEAD = "ego_route", "main_route", "ahead_route"
TRAIL_POS: float = 180.0
LEAD_GAP: float = 32.0                 # SUMO 后端固定；toy 后端镜像参考 toy_env 的 20.0
TOY_LEAD_GAP: float = 20.0
BG_BEHIND_SPACING: float = 80.0
BG_AHEAD_SPACING: float = 120.0

SCENE_DIR: Path = E4_ROOT / "config" / "sumo"


def resolve_sumo_binary(name: str = "sumo") -> str:
    """解析 SUMO 可执行文件：优先 `sumolib.checkBinary`（依赖 wheel 设置的 SUMO_HOME），
    否则退回裸名字（要求 PATH 上有 sumo）。"""
    try:
        import sumolib  # type: ignore
        return str(sumolib.checkBinary(name))
    except Exception:
        return str(name)

# 基线初态支持范围（协议 §2.1）
INITIAL_GAP_RANGE: Tuple[float, float] = (12.0, 22.0)
RELATIVE_SPEED_RANGE: Tuple[float, float] = (-3.0, 0.0)
MAIN_SPEED_RANGE: Tuple[float, float] = (12.0, 16.0)

# 终止原因枚举（审计用；互斥主因 + 可并存的违例位）
TERMINATION_REASONS: Tuple[str, ...] = (
    "running", "merged", "collision", "tailgate", "abnormal_removal", "normal_arrival", "timeout",
)


@dataclass
class InitCondition:
    """独立车辆初始状态（协议 §2.1 支持范围）。"""

    initial_gap: float = 18.0
    relative_speed: float = -2.0
    main_speed: float = 14.0
    seed: int = 0

    @staticmethod
    def sample(rng: np.random.Generator, seed: Optional[int] = None) -> "InitCondition":
        """从固定支持范围均匀采样（映射按 SUMO reset 语义）。"""
        return InitCondition(
            initial_gap=float(rng.uniform(*INITIAL_GAP_RANGE)),
            relative_speed=float(rng.uniform(*RELATIVE_SPEED_RANGE)),
            main_speed=float(rng.uniform(*MAIN_SPEED_RANGE)),
            seed=int(rng.integers(0, 2**31 - 1)) if seed is None else int(seed),
        )

    def to_dict(self) -> dict:
        return {"initial_gap": self.initial_gap, "relative_speed": self.relative_speed,
                "main_speed": self.main_speed, "seed": self.seed}


@dataclass
class EpisodeAudit:
    """单 episode 的执行/安全审计（预定义判据，不按结果改变）。"""

    regime: str = "A"
    steps: int = 0
    plan_requests: int = 0
    executed_as_planned: int = 0
    commands_constrained: int = 0
    commands_rejected: int = 0
    collisions: int = 0
    tailgates: int = 0
    abnormal_removals: int = 0
    normal_arrivals: int = 0
    timeouts: int = 0
    merged: int = 0
    collector_cutoffs: int = 0          # 只由 stream 层写入；env 自身始终为 0
    accel_residuals: List[float] = field(default_factory=list)

    @property
    def override_rate(self) -> float:
        return 1.0 - self.executed_as_planned / max(1, self.plan_requests)

    @property
    def mean_abs_accel_residual(self) -> float:
        if not self.accel_residuals:
            return float("nan")
        return float(np.mean(np.abs(np.asarray(self.accel_residuals))))

    @property
    def max_abs_accel_residual(self) -> float:
        if not self.accel_residuals:
            return float("nan")
        return float(np.max(np.abs(np.asarray(self.accel_residuals))))

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "accel_residuals"}
        d["override_rate"] = self.override_rate
        d["mean_abs_accel_residual"] = self.mean_abs_accel_residual
        d["max_abs_accel_residual"] = self.max_abs_accel_residual
        return d


def _termination_flags(info: dict) -> Tuple[bool, bool, str]:
    """把后端 info 归约为 (terminated, truncated, reason)。

    - `terminated`：环境意义上的终止（任务成功 / 碰撞 / 贴尾 / 异常移除）。
    - `truncated`：时间上限截断（timeout）；`collector_cutoff` 不在本函数中处理。
    """
    if info.get("merged"):
        return True, False, "merged"
    if info.get("collision"):
        return True, False, "collision"
    if info.get("tailgate"):
        return True, False, "tailgate"
    if info.get("abnormal_removal"):
        return True, False, "abnormal_removal"
    if info.get("normal_arrival"):
        return True, False, "normal_arrival"
    if info.get("timeout"):
        return False, True, "timeout"
    return False, False, "running"


class BaseRegimeEnv:
    """E4 环境接口（两种后端共用；`regime` 全部来自 `src/regimes.py`）。"""

    backend: str = "base"

    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: float) -> Tuple[np.ndarray, bool, dict]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # ---- 供 §8.5 前缀重放审计共用（两种后端一致）----
    def replay_to_branch(self, actions: Sequence[float], branch_point: int,
                         regime: Optional[str] = None,
                         init: Optional[InitCondition] = None) -> "BaseRegimeEnv":
        """从 episode 起点重放相同动作前缀到分叉点。"""
        self.reset(regime if regime is not None else self.regime,
                   init if init is not None else self.last_init)
        for a in list(actions)[: int(branch_point)]:
            self.step(float(a))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# --------------------------------------------------------------------------- #
# SUMO 后端
# --------------------------------------------------------------------------- #
class SumoRampMergeEnv(BaseRegimeEnv):
    """SUMO + TraCI 反应式匝道并线场景（E4 生产后端）。"""

    backend = "sumo"
    _instance_counter = 0

    def __init__(
        self,
        regime: str = "A",
        scene_dir: str | Path | None = None,
        sumo_binary: Optional[str] = None,
        step_length: float = DT,
        tailgate_m: float = TAILGATE_M,
        max_steps: int = MAX_EPISODE_STEPS,
        n_bg_behind: int = 2,
        n_bg_ahead: int = 1,
        lead_gap: float = LEAD_GAP,
        lane_change_mode: int = LC_MODE_EGO,
    ):
        if not HAVE_SUMO:
            raise RuntimeError(
                f"需要 SUMO/traci 才能实例化 SumoRampMergeEnv：{_SUMO_ERR}。"
                f"toy 后端只用于开发/测试，不能充当正式 SUMO 数据。"
            )
        regimes.get(regime)  # 校验机制 ID
        d = Path(scene_dir) if scene_dir is not None else SCENE_DIR
        self.net_file = d / "ramp_merge.net.xml"
        self.route_file = d / "ramp_merge.rou.xml"
        self.sumocfg_file = d / "ramp_merge.sumocfg"
        for p in (self.net_file, self.route_file, self.sumocfg_file):
            if not p.exists():
                raise FileNotFoundError(f"缺少 SUMO 场景文件：{p}")

        self.regime = regime
        self.sumo_binary = resolve_sumo_binary(sumo_binary or "sumo")
        self.dt = float(step_length)
        self.tailgate_m = float(tailgate_m)
        self.max_steps = int(max_steps)
        self.n_bg_behind = int(n_bg_behind)
        self.n_bg_ahead = int(n_bg_ahead)
        self.lead_gap = float(lead_gap)
        self.lane_change_mode = int(lane_change_mode)

        SumoRampMergeEnv._instance_counter += 1
        self._label = f"e4_ramp_{SumoRampMergeEnv._instance_counter}_{id(self)}"
        self._conn = None

        self.audit = EpisodeAudit(regime=regime)
        self.state = np.zeros(OBS_DIM, dtype=np.float64)
        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        self._merged_done = False
        self._traj_actions: List[float] = []
        self._last_regime = regime
        self.last_init = InitCondition()
        self._last_known: Dict[str, Dict[str, float]] = {}
        self._known_vehicles: set = set()
        self._spec_speeds: Dict[str, float] = {}

        self._L_main_in = self._L_main_out = self._L_ramp = 0.0
        self._ramp_x0 = self._ramp_x1 = self._main_out_x0 = self._x_merge = self._x_ego0 = 0.0
        self._collision_now = False
        self._abnormal_now = False

    # ---- 连接管理 ----
    def _cmd(self, seed: int) -> List[str]:
        cmd = [
            self.sumo_binary,
            "-c", str(self.sumocfg_file),
            "--step-length", f"{self.dt}",
            "--seed", str(int(seed)),
            "--random", "false",
            "--collision.action", "remove",
            "--no-step-log",
            "--duration-log.disable", "true",
        ]
        # traci.start 会自行追加 --remote-port；显式传入会导致 SUMO 退出。
        assert "--remote-port" not in cmd, "禁止显式传 --remote-port（traci.start 会自行追加）"
        return cmd

    def _start(self, seed: int) -> None:
        cmd = self._cmd(seed)
        if self._conn is not None:
            traci.switch(self._label)
            self._conn.load(cmd[1:])       # 同一连接重载：不重新分配端口
            return
        traci.start(cmd, label=self._label)
        traci.switch(self._label)
        self._conn = traci.getConnection(self._label)

    def close(self) -> None:
        if not HAVE_SUMO or traci is None or self._conn is None:
            return
        try:
            conn = traci.getConnection(self._label)
            if conn is not None:
                conn.close()
        except Exception:
            pass
        self._conn = None

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    # ---- 环境接口 ----
    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        regimes.get(regime)
        init = init or InitCondition()
        self.regime = regime
        self.last_init = init
        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        self._merged_done = False
        self._traj_actions = []
        self.audit = EpisodeAudit(regime=regime)
        self._last_known = {v: {"x": 0.0, "v": 0.0} for v in (EGO, TRAIL, LEAD)}
        self._collision_now = False
        self._abnormal_now = False

        self._start(seed=int(init.seed))
        self._cache_geometry()
        self._add_vehicles()
        traci.simulationStep()             # 让所有 "now" 车辆离场（departSpeed=0，位置正确）
        self._set_initial_speeds()
        self._x_ego0 = float(traci.vehicle.getPosition(EGO)[0])
        return self._read_obs()

    def step(self, action: float) -> Tuple[np.ndarray, bool, dict]:
        traci.switch(self._label)
        if self._conn is None or not traci.isLoaded():
            raise RuntimeError("SumoRampMergeEnv.step 需先 reset()")

        a_req = float(action)
        self.audit.plan_requests += 1
        ego_alive = EGO in traci.vehicle.getIDList()
        v_before = float(traci.vehicle.getSpeed(EGO)) if ego_alive else self._last_known[EGO]["v"]

        a_safe = float(np.clip(a_req, -EGO_MAX_DECEL, EGO_MAX_ACCEL))
        v_target = float(np.clip(v_before + a_safe * self.dt, 0.0, VMAX))
        if not ego_alive:
            self.audit.commands_rejected += 1
        else:
            traci.vehicle.setSpeedMode(EGO, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(EGO, v_target)

        self._apply_traffic_response()
        self._attempt_lane_change()
        traci.simulationStep()

        v_after = float(traci.vehicle.getSpeed(EGO)) if EGO in traci.vehicle.getIDList() else v_before
        a_actual = (v_after - v_before) / self.dt
        self.audit.accel_residuals.append(float(a_actual - a_req))
        if ego_alive:
            if abs(a_req - a_safe) > 1e-6:
                self.audit.commands_constrained += 1
            elif abs(a_actual - a_safe) > ACCEL_TOL:
                self.audit.commands_constrained += 1
            else:
                self.audit.executed_as_planned += 1

        self._audit_physics()
        obs = self._read_obs()
        self.t += 1
        self.audit.steps = self.t
        info = self._termination(obs)
        info.update(action_requested=a_req, action_actual=a_actual,
                    action_residual=a_actual - a_req, lane_change_mode=self.lane_change_mode,
                    gap_definition="longitudinal_position_difference", backend=self.backend)
        self._traj_actions.append(a_req)
        return obs, bool(info["done"]), info

    # ---- 内部：几何 / 车辆 / 观测 ----
    def _cache_geometry(self) -> None:
        self._L_main_in = float(traci.lane.getLength(f"{MAIN_IN}_0"))
        self._L_main_out = float(traci.lane.getLength(f"{MAIN_OUT}_0"))
        self._L_ramp = float(traci.lane.getLength(f"{RAMP}_0"))
        ramp_shape = traci.lane.getShape(f"{RAMP}_0")
        self._ramp_x0, self._ramp_x1 = float(ramp_shape[0][0]), float(ramp_shape[-1][0])
        self._main_out_x0 = float(traci.lane.getShape(f"{MAIN_OUT}_0")[0][0])
        self._x_merge = float(traci.junction.getPosition(JUNCTION)[0])

    def _x_safe(self, veh: str) -> float:
        if veh in traci.vehicle.getIDList():
            x = float(traci.vehicle.getPosition(veh)[0])
            self._last_known[veh]["x"] = x
            return x
        return self._last_known[veh]["x"]

    def _v_safe(self, veh: str) -> float:
        if veh in traci.vehicle.getIDList():
            v = float(traci.vehicle.getSpeed(veh))
            self._last_known[veh]["v"] = v
            return v
        return self._last_known[veh]["v"]

    def _ramp_pos_for_x(self, x: float) -> float:
        frac = (float(x) - self._ramp_x0) / (self._ramp_x1 - self._ramp_x0)
        return float(np.clip(frac, 0.0, 1.0) * self._L_ramp)

    def _add_vehicles(self) -> None:
        init = self.last_init
        v_trail = float(init.main_speed)
        v_lead = float(init.main_speed)
        v_ego = float(max(0.0, v_trail + init.relative_speed))
        trail_x = float(TRAIL_POS)
        lead_x = float(TRAIL_POS + self.lead_gap)
        ego_x = trail_x - float(init.initial_gap)
        ego_pos = self._ramp_pos_for_x(ego_x)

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

        self._spec_speeds = {}
        self._known_vehicles = set()
        for vid, typeID, route, pos, spd in specs:
            traci.vehicle.add(vid, route, typeID=typeID, depart="now", departLane="0",
                              departPos=str(float(pos)), departSpeed="0")
            self._spec_speeds[vid] = float(spd)
            self._known_vehicles.add(vid)

    def _set_initial_speeds(self) -> None:
        for vid, spd in self._spec_speeds.items():
            traci.vehicle.setSpeedMode(vid, SAFE_SPEED_MODE)
            traci.vehicle.setPreviousSpeed(vid, float(spd))
            traci.vehicle.setSpeed(vid, float(spd))
        traci.vehicle.setLaneChangeMode(EGO, self.lane_change_mode)

    def _ego_on_main(self) -> bool:
        return (EGO in traci.vehicle.getIDList()
                and traci.vehicle.getRoadID(EGO) == MAIN_OUT
                and traci.vehicle.getLaneIndex(EGO) == 0)

    @staticmethod
    def _merge_intent(x_e: float, x_trail: float, l_e: float) -> float:
        """并线意图：自车尚未上主线、且距 trailing 后方 APPROACH_M 内。"""
        return 1.0 if (l_e < 1.0 and (x_trail - x_e) < APPROACH_M) else 0.0

    def _read_obs(self) -> np.ndarray:
        x_e = self._x_safe(EGO) - self._x_ego0
        x_t = self._x_safe(TRAIL) - self._x_ego0
        x_l = self._x_safe(LEAD) - self._x_ego0
        v_e, v_t, v_l = self._v_safe(EGO), self._v_safe(TRAIL), self._v_safe(LEAD)
        l_e = 1.0 if self._ego_on_main() else 0.0
        intent = self._merge_intent(x_e, x_t, l_e)
        self.state = np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent],
                              dtype=np.float64)
        return self.state.copy()

    def _apply_traffic_response(self) -> None:
        """他车纵向响应：只改一项机制（trailing 的响应参数）。"""
        x_e, x_t, x_l = self._x_safe(EGO), self._x_safe(TRAIL), self._x_safe(LEAD)
        v_t, v_l = self._v_safe(TRAIL), self._v_safe(LEAD)
        l_e = 1.0 if self._ego_on_main() else 0.0
        intent = self._merge_intent(x_e, x_t, l_e)

        gap_to_ego = x_e - x_t
        headway_to_front = x_l - x_t
        a_trail = regimes.main_lane_accel(self.regime, gap_to_ego, intent,
                                          headway_to_front, v_t)
        p = regimes.get(self.regime)
        a_lead = float(np.clip(0.3 * (p.desired_speed - v_l), -LEAD_MAX_DECEL, LEAD_MAX_ACCEL))

        ids = traci.vehicle.getIDList()
        if TRAIL in ids:
            traci.vehicle.setSpeedMode(TRAIL, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(TRAIL, float(np.clip(v_t + a_trail * self.dt, 0.0, VMAX)))
        if LEAD in ids:
            traci.vehicle.setSpeedMode(LEAD, SAFE_SPEED_MODE)
            traci.vehicle.setSpeed(LEAD, float(np.clip(v_l + a_lead * self.dt, 0.0, VMAX)))

    def _attempt_lane_change(self) -> None:
        if EGO not in traci.vehicle.getIDList():
            return
        if traci.vehicle.getRoadID(EGO) != MAIN_OUT or traci.vehicle.getLaneIndex(EGO) != 1:
            return
        x_e, x_t, x_l = self._x_safe(EGO), self._x_safe(TRAIL), self._x_safe(LEAD)
        if (x_e - x_t) < LC_SAFE_GAP or (x_l - x_e) < LC_SAFE_GAP:
            return
        traci.vehicle.changeLane(EGO, 0, 100.0)

    def _audit_physics(self) -> None:
        self._collision_now = False
        n_col = 0
        try:
            n_col = max(n_col, int(traci.simulation.getCollidingVehiclesNumber()))
        except Exception:
            pass
        try:
            n_col = max(n_col, len(traci.simulation.getCollisions()))
        except Exception:
            pass
        self._collision_now = n_col > 0
        # 计数统一放在 _termination（每步最多一次），避免同一碰撞被两处重复计数
        # （参考实现 _audit_physics 与 _termination 都会 +1）。

        self._abnormal_now = False
        try:
            self.audit.abnormal_removals += int(traci.simulation.getStartingTeleportNumber())
        except Exception:
            pass

        cur = set(traci.vehicle.getIDList())
        gone = self._known_vehicles - cur
        if gone:
            try:
                arrived_ids = set(traci.simulation.getArrivedIDList())
            except Exception:
                arrived_ids = set()
            abnormal_ids = gone - arrived_ids
            self._abnormal_now = EGO in abnormal_ids
            if abnormal_ids:
                self.audit.abnormal_removals += len(abnormal_ids)
            if EGO in arrived_ids:
                self.audit.normal_arrivals += 1
            self._known_vehicles = cur

    def _termination(self, obs: np.ndarray) -> dict:
        x_e, v_e, l_e, gap_trail, v_t, gap_lead, v_l, intent = obs
        gap = float(gap_trail)
        speed_ok = 0.6 * v_t <= v_e <= 1.5 * v_t

        safe = (l_e >= 1.0) and (gap >= self.tailgate_m) and (gap_lead >= self.tailgate_m) and speed_ok
        self._safe_steps = self._safe_steps + 1 if safe else 0
        crowd = (l_e >= 1.0) and (0.0 <= gap < self.tailgate_m)
        self._crowd_steps = self._crowd_steps + 1 if crowd else 0

        info = {"regime": self.regime, "collision": False, "tailgate": False, "merged": False,
                "timeout": False, "gap": gap, "abnormal_removal": False, "normal_arrival": False}

        if self._safe_steps >= MERGE_DWELL and not self._merged_done:
            self._merged_done = True
            info["merged"] = True
            self.audit.merged += 1
        elif self._crowd_steps >= CROWD_DWELL:
            info["tailgate"] = True
            self.audit.tailgates += 1

        ego_gone = EGO not in traci.vehicle.getIDList()
        info["abnormal_removal"] = bool(ego_gone and self._abnormal_now)
        info["normal_arrival"] = bool(ego_gone and not self._abnormal_now)
        if self._collision_now or ((l_e >= 1.0) and gap_lead <= 0.5):
            info["collision"] = True
            self.audit.collisions += 1      # 每步最多一次（合并两个信号）
        if self.t >= self.max_steps:
            info["timeout"] = True
            self.audit.timeouts += 1

        info["done"] = bool(info["merged"] or info["collision"] or info["tailgate"]
                            or info["timeout"] or ego_gone)
        term, trunc, reason = _termination_flags(info)
        info["terminated"], info["truncated"], info["reason"] = term, trunc, reason
        info["collector_cutoff"] = False        # 只由 stream 层写入
        return info

    def verify_safety_modes(self) -> dict:
        """读回自车实际 lane-change / speed mode 并逐位解释（开发审计）。"""
        traci.switch(self._label)
        if self._conn is None or not traci.isLoaded():
            raise RuntimeError("verify_safety_modes 需先 reset()")
        lcm = int(traci.vehicle.getLaneChangeMode(EGO))
        sm = int(traci.vehicle.getSpeedMode(EGO))
        return {
            "lane_change_mode": lcm,
            "matches_configured": bool(lcm == self.lane_change_mode),
            "lc_bits": {
                "strategic": (lcm >> 0) & 0b11,
                "cooperative": (lcm >> 2) & 0b11,
                "speed_gain": (lcm >> 4) & 0b11,
                "right_drive": (lcm >> 6) & 0b11,
                "respect_others_on_traci": (lcm >> 8) & 0b11,
                "sublane": (lcm >> 10) & 0b11,
            },
            "speed_mode": sm,
            "speed_mode_safe_speed": bool(sm & 1),
            "speed_mode_max_accel": bool(sm & 2),
            "speed_mode_max_decel": bool(sm & 4),
            "speed_mode_right_of_way": bool(sm & 8),
        }


# --------------------------------------------------------------------------- #
# 开发/测试用确定性 toy 后端
# --------------------------------------------------------------------------- #
class ToyRampMergeEnv(BaseRegimeEnv):
    """**仅用于开发与单元测试**的确定性对象状态环境（无 SUMO 依赖）。

    动力学与终止判据逐行镜像 `reference/charter_v1/src/env/toy_env.py`，只是把响应函数换成
    E4 的 `regimes.main_lane_accel`（A/B 与参考逐位一致，C/D/P* 为 E4 机制）。
    它**不能**充当正式 SUMO 数据，也不会被 `make_env` 静默选中：必须显式
    `backend="toy"`，并且 `SumoRampMergeEnv` 在缺 SUMO 时抛错而非回退。
    """

    backend = "toy"

    def __init__(self, tailgate_m: float = TAILGATE_M, max_steps: int = MAX_EPISODE_STEPS):
        self.tailgate_m = float(tailgate_m)
        self.max_steps = int(max_steps)
        self.regime = "A"
        self.t = 0
        self.state = np.zeros(OBS_DIM)
        self._safe_steps = 0
        self._crowd_steps = 0
        self.audit = EpisodeAudit(regime="A")
        self.last_init = InitCondition()

    # ---- 观测（ego 相对坐标，与参考一致）----
    @staticmethod
    def _obs(x_e, v_e, l_e, x_t, v_t, x_l, v_l, intent) -> np.ndarray:
        return np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent],
                        dtype=np.float64)

    def reset(self, regime: str, init: Optional[InitCondition] = None) -> np.ndarray:
        regimes.get(regime)
        init = init or InitCondition()
        self.regime = regime
        self.last_init = init
        self.t = 0
        self._safe_steps = 0
        self._crowd_steps = 0
        self.audit = EpisodeAudit(regime=regime)
        x_trail = float(init.initial_gap)
        x_lead = float(init.initial_gap) + TOY_LEAD_GAP
        v_trail = float(init.main_speed)
        v_lead = float(init.main_speed)
        v_e = max(0.0, v_trail + float(init.relative_speed))
        self.state = self._obs(0.0, v_e, 0.0, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent()
        return self.state.copy()

    def step(self, action: float) -> Tuple[np.ndarray, bool, dict]:
        s = self.state
        a_e = float(action)
        self.audit.plan_requests += 1
        x_e, v_e, l_e = s[I_XE], s[I_VE], s[I_LE]
        x_trail, v_trail = x_e - s[I_XT], s[I_VT]
        x_lead, v_lead = x_e + s[I_XL], s[I_VL]
        intent = s[I_INTENT]

        v_e = float(np.clip(v_e + a_e * DT, 0.0, VMAX))
        x_e = x_e + v_e * DT

        # 与 SUMO 后端统一时间索引：响应使用**决策时刻**（本步自车位移之前）的间隙与 intent。
        # 参考 toy_env 把"自车已前移、trail 未前移"的 gap 传给 main_lane_accel，而 intent 仍取自
        # 决策时刻状态，两者时间索引不一致；E4 统一为同一时间索引（见 method_diff.md）。
        gap_to_ego = float(s[I_XT])
        p = regimes.get(self.regime)
        a_trail = regimes.main_lane_accel(self.regime, gap_to_ego, intent,
                                          headway_to_front=x_lead - x_trail, speed=v_trail)
        v_trail = float(np.clip(v_trail + a_trail * DT, 0.0, VMAX))
        x_trail = x_trail + v_trail * DT

        a_lead = float(np.clip(0.3 * (p.desired_speed - v_lead), -LEAD_MAX_DECEL, LEAD_MAX_ACCEL))
        v_lead = float(np.clip(v_lead + a_lead * DT, 0.0, VMAX))
        x_lead = x_lead + v_lead * DT

        self.state = self._obs(x_e, v_e, l_e, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent()
        self.t += 1
        self.audit.steps = self.t

        # toy 后端**没有** SUMO 级安全层：命令被精确执行（与参考 toy_env 一致），
        # 残差恒为 0。这里只记录"如果走 SUMO 安全层，该命令是否会被裁剪"，
        # 以便与 SUMO 后端的 commands_constrained 语义对齐。
        a_actual = float(a_e)
        self.audit.accel_residuals.append(0.0)
        a_safe = float(np.clip(a_e, -EGO_MAX_DECEL, EGO_MAX_ACCEL))
        if abs(a_e - a_safe) > 1e-6:
            self.audit.commands_constrained += 1
        else:
            self.audit.executed_as_planned += 1

        gap = x_e - x_trail
        gap_lead = x_lead - x_e
        info = {"regime": self.regime, "collision": False, "tailgate": False, "merged": False,
                "timeout": False, "gap": float(gap), "abnormal_removal": False,
                "normal_arrival": False}
        speed_ok = 0.6 * v_trail <= v_e <= 1.5 * v_trail
        safe = (gap >= self.tailgate_m) and (gap_lead >= self.tailgate_m) and speed_ok and (intent > 0.5)
        self._safe_steps = self._safe_steps + 1 if safe else 0
        crowd = (0.0 <= gap < self.tailgate_m) and (intent > 0.5)
        self._crowd_steps = self._crowd_steps + 1 if crowd else 0

        if self._safe_steps >= MERGE_DWELL and self.state[I_LE] < 1.0:
            self.state[I_LE] = 1.0
            info["merged"] = True
            self.audit.merged += 1
        elif self._crowd_steps >= CROWD_DWELL:
            info["tailgate"] = True
            self.audit.tailgates += 1
        elif x_e >= x_lead - 0.5:
            info["collision"] = True
            self.audit.collisions += 1
        if self.t >= self.max_steps:
            info["timeout"] = True
            self.audit.timeouts += 1

        info["done"] = bool(info["merged"] or info["collision"] or info["tailgate"]
                            or info["timeout"])
        term, trunc, reason = _termination_flags(info)
        info["terminated"], info["truncated"], info["reason"] = term, trunc, reason
        info["collector_cutoff"] = False
        info.update(action_requested=a_e, action_actual=a_actual,
                    action_residual=a_actual - a_e, lane_change_mode=LC_MODE_EGO,
                    gap_definition="longitudinal_position_difference", backend=self.backend)
        return self.state.copy(), bool(info["done"]), info

    def _update_intent(self) -> None:
        s = self.state
        self.state[I_INTENT] = 1.0 if (s[I_LE] < 1.0 and (-s[I_XT]) < APPROACH_M) else 0.0


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def make_env(backend: str = "sumo", regime: str = "A", **kwargs) -> BaseRegimeEnv:
    """显式选择后端。绝不静默回退：`sumo` 缺依赖即抛错。"""
    if backend == "sumo":
        return SumoRampMergeEnv(regime=regime, **kwargs)
    if backend == "toy":
        return ToyRampMergeEnv(**{k: v for k, v in kwargs.items()
                                  if k in ("tailgate_m", "max_steps")})
    raise ValueError(f"未知 backend {backend!r}（可选 'sumo' / 'toy'）")


def scenario_hashes(scene_dir: str | Path | None = None) -> Dict[str, str]:
    """E4 侧 SUMO 场景资产 hash（用于 manifest / 面板 hash）。"""
    d = Path(scene_dir) if scene_dir is not None else SCENE_DIR
    out = {}
    for name in ("ramp_merge.net.xml", "ramp_merge.rou.xml", "ramp_merge.sumocfg"):
        p = d / name
        out[name] = regimes.sha256_file(p) if p.exists() else "MISSING"
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="E4 环境最小自检")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--regime", default="A")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    env = make_env(args.backend, regime=args.regime)
    obs = env.reset(args.regime, InitCondition())
    print(f"backend={env.backend} regime={args.regime} obs0={np.round(obs, 3)}")
    for i in range(args.steps):
        obs, done, info = env.step(0.5)
        print(f"  t={env.t:3d} gap={info['gap']:7.3f} reason={info['reason']:<10} "
              f"v_trail={obs[I_VT]:6.3f} intent={obs[I_INTENT]:.0f}")
        if done:
            break
    print("audit:", env.audit.to_dict())
    env.close()
