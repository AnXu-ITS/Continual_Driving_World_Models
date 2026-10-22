"""情境（regime）响应模型：只改变"主路车对自车并线意图的响应规律"。

§7.3 约束：
- A/B 保留相同车辆物理、基础跟驰/安全规则、交通规模、任务目标。
- 不能通过让 B 车辆故意撞击自车制造退化。
- 响应必须取决于自车当前位置、相对运动、并线行为（不能靠固定日志替换）。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RegimeParams:
    """主路车对自车并线意图的纵向响应参数。"""
    # yield_gain：自车进入并线意图区（merge intent）后，主路车对"间隙不足"的减速响应强度。
    # A（yield）> 0：减速让出间隙；B（no_yield）≈ 0：保持行驶。
    yield_gain: float
    # 跟驰安全项（两情境一致，保证不会故意撞击）
    headway_gain: float = 0.5
    max_decel: float = 3.0      # 最大减速（m/s^2），物理上界一致
    max_accel: float = 2.0
    desired_speed: float = 15.0


REGIMES = {
    "A": RegimeParams(yield_gain=1.2, headway_gain=0.5),   # yield
    "B": RegimeParams(yield_gain=0.0, headway_gain=0.5),   # no_yield
}


def main_lane_accel(regime: str, gap_to_ego: float, ego_merge_intent: float,
                    headway_to_front: float, speed: float) -> float:
    """主路车纵向加速度（m/s^2）。

    - ego_merge_intent ∈ [0,1]：自车是否进入并线意图区（由位置/横向运动决定）。
    - gap_to_ego：主路车与自车纵向间隙（可负，表示自车在主路车前方）。
    - 只有在自车确有并线意图且间隙不足时，A 才额外减速让行；B 保持跟驰规则。
    """
    p = REGIMES[regime]
    # 基础跟驰（对前方车辆的 headway 保持，两情境一致）
    follow = p.headway_gain * (headway_to_front - _desired_headway(speed))
    # 让行项：仅在自车有意图、且自车位于主路车后方较近时触发
    yield_term = 0.0
    if ego_merge_intent > 0.5 and gap_to_ego < _yield_zone_m(speed):
        # 间隙越不足、意图越强，减速越多；B 的 yield_gain=0 故不减速
        yield_term = -p.yield_gain * ego_merge_intent * (1.0 - gap_to_ego / _yield_zone_m(speed))
    accel = follow + yield_term
    return float(min(max(accel, -p.max_decel), p.max_accel))


def _desired_headway(speed: float) -> float:
    """简单恒定车头时距（秒），两情境一致。"""
    return 1.6 * speed + 4.0


def _yield_zone_m(speed: float) -> float:
    """让行判断的纵向间隙阈值（随速度增大）。"""
    return 2.0 * speed + 6.0
