"""E4 机制（regime）响应模型：A/B/C/D + 探针 P1/P2/Pdev。

设计依据
--------
- 协议 §2.2（E4-LONG-WM-DESIGN-v1.0）给出四个机制的**相对**设计语义。
- 交接 §6.2（REMOTE-HANDOFF-v1.0）修订了 C/D 的实现语义，并明确指出原草案
  "yield zone × 0.65 叫较晚让行" 是设计缺口（v=15、g=-5 时让行项由约 −1.367 变 −1.456，
  响应更强而非延后）。

本模块的公式**逐字继承** `reference/charter_v1/src/env/regimes.py`：

    follow      = headway_gain * (headway_to_front - desired_headway(speed))
    desired_headway(s) = 1.6 * s + 4.0
    zone(s)     = 2.0 * s + 6.0
    yield_term  = -yield_gain * intent * (1 - gap_to_ego / zone(s))
                  （仅当 intent > 0.5 且 gap_to_ego < zone(s)）
    accel       = clip(follow + yield_term, -max_decel, +max_accel)

A/B 参数与参考基线完全相同（yield_gain 1.2 / 0.0，headway_gain 0.5），因此在闭环中
A、B 与参考实现逐位一致（见 tests/test_regimes.py 的 parity 测试）。

E4 的两个语义修订（交接 §6.2）
------------------------------
1. **C（较晚让行）= 触发门，而不是让行区缩放。**
   让行**区** zone(s) 在 C 中保持与 A 相同（`yield_zone_scale = 1.0`），让行**幅度**尺度也
   保持与 A 相同（`yield_gain` 不变），但给后车响应增加一个显式触发门：
   只有 `gap_to_ego > trigger_gap_m` 时让行项才生效。
   A 的让行在实际闭环中的开启点完全由可观测 intent 决定，而 intent 的开启条件是
   `x_trail - x_e < APPROACH_M`，即 `gap_to_ego > -APPROACH_M = -10.0`。
   因此把 A 的"有效触发起点"记为 `g_on(A) = -10.0`，则
   `trigger_gap_m = trigger_scale_vs_A * g_on(A)`。
   C 取 `trigger_scale_vs_A = 0.65` → `trigger_gap_m = -6.5 m`，即自车必须比 A 的情况再
   接近 3.5 m 才开始得到让行。这保留了协议原定的 0.65 系数，但把它从"让行区缩放"搬到
   交接 §6.2 指定的"触发门"上：0.65 **依旧是**那个系数，只是作用对象正确了。
   于是 C 真的更**晚**（在 gap ∈ (-10, -6.5] 上 A 让行、C 完全不让），而不是更强。
   注意该门值 `-6.5` 是交接明确标注的**开发候选值**，不是已验证的驾驶参数，
   以 `C_TRIGGER_GATE_M` 常量与 `trigger_gap_m` 字段显式参数化。

2. **D（较保守跟驰）= 期望 headway 的"时间项"倍率。**
   `desired_headway(s) = headway_scale * (1.6 * s) + 4.0`，静止距离 4.0 m **不变**
   （`headway_standstill_m = 4.0`）。D 取 `headway_scale = 1.25`。
   若改用整段距离倍率 `1.25 * (1.6 s + 4)`，含义不同（静止距离也被放大到 5.0 m），
   本实现不采用；`headway_standstill_m` 字段保留以便审计这一区别。

P1/P2/Pdev 的 `trigger` 字段使用**同一套新语义**（`trigger_gap_m = trigger_scale_vs_A * -10.0`），
不允许一处乘 zone、一处改 intent。

可观测性约束
------------
`main_lane_accel` 的输入只包含环境里可观测的量（gap、intent、headway、speed）。机制 ID、
block ID、文件路径、随机种子等**永不**进入模型；它们只在流生成器与评价器的审计记录中出现。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# 与参考基线一致的物理 / 几何常量（只读复制，不修改参考树）
# --------------------------------------------------------------------------- #
APPROACH_M: float = 10.0          # 并线意图判定距离（toy_env.APPROACH_M / sumo_scenario.APPROACH_M）
HEADWAY_TIME_S: float = 1.6       # _desired_headway 的时间项系数（参考基线）
HEADWAY_STANDSTILL_M: float = 4.0 # _desired_headway 的静止距离（参考基线）
YIELD_ZONE_TIME_S: float = 2.0    # _yield_zone_m 的时间项系数（参考基线）
YIELD_ZONE_STANDSTILL_M: float = 6.0  # _yield_zone_m 的静止距离（参考基线）
BASE_YIELD_GAIN_A: float = 1.2    # 参考基线 A 的 yield_gain
BASE_HEADWAY_GAIN: float = 0.5    # 参考基线 A/B 的 headway_gain
DEFAULT_MAX_DECEL: float = 3.0    # 参考基线 max_decel
DEFAULT_MAX_ACCEL: float = 2.0    # 参考基线 max_accel
DEFAULT_DESIRED_SPEED: float = 15.0  # 参考基线 desired_speed（leading 巡航）

# A 的"有效让行触发起点"（m）：由可观测 intent 的开启条件 gap_to_ego > -APPROACH_M 决定。
A_EFFECTIVE_TRIGGER_GAP_M: float = -APPROACH_M

# C 触发门的开发候选值（交接 §6.2 示例值；= 0.65 * A_EFFECTIVE_TRIGGER_GAP_M）
C_TRIGGER_GATE_M: float = -6.5
C_TRIGGER_SCALE_VS_A: float = C_TRIGGER_GATE_M / A_EFFECTIVE_TRIGGER_GAP_M  # = 0.65


@dataclass(frozen=True)
class RegimeParams:
    """一个机制的全部响应参数（相对参考基线 A 的绝对化结果）。"""

    regime_id: str
    role: str                     # main_stream / probe / probe_dev
    description: str              # 中文语义标签（仅审计）

    yield_gain: float             # 让行增益（绝对）
    headway_gain: float = BASE_HEADWAY_GAIN
    headway_scale: float = 1.0    # 期望 headway 的时间项倍率（1.0 = 参考基线）
    headway_standstill_m: float = HEADWAY_STANDSTILL_M
    yield_zone_scale: float = 1.0 # E4 全部机制固定为 1.0（明确不缩放让行区）
    trigger_gap_m: Optional[float] = None  # None = 无附加门（仅由 intent 决定开启）
    max_decel: float = DEFAULT_MAX_DECEL
    max_accel: float = DEFAULT_MAX_ACCEL
    desired_speed: float = DEFAULT_DESIRED_SPEED

    # ---- 相对 A 的声明（登记用；不参与计算）----
    yield_gain_scale_vs_A: float = 1.0
    trigger_scale_vs_A: Optional[float] = None   # None = A/B 的"无门"语义
    notes: str = ""

    # ---- 派生量 ----
    def desired_headway(self, speed: float) -> float:
        """期望车头间距（m）：时间项被 headway_scale 缩放，静止距离不变。"""
        return self.headway_scale * (HEADWAY_TIME_S * speed) + self.headway_standstill_m

    def yield_zone_m(self, speed: float) -> float:
        """让行判断的纵向间隙阈值（m）。E4 全部机制 yield_zone_scale = 1.0。"""
        return self.yield_zone_scale * (YIELD_ZONE_TIME_S * speed + YIELD_ZONE_STANDSTILL_M)

    @property
    def effective_trigger_gap_m(self) -> float:
        """让行项的**有效**开启下界（m，闭区间外沿）。None 门时取 A 的 intent 起点。"""
        return A_EFFECTIVE_TRIGGER_GAP_M if self.trigger_gap_m is None else float(self.trigger_gap_m)

    def yield_active(self, gap_to_ego: float, ego_merge_intent: float, speed: float) -> bool:
        """让行项是否生效（与 main_lane_accel 内部条件严格一致）。"""
        if not (ego_merge_intent > 0.5):
            return False
        if not (gap_to_ego < self.yield_zone_m(speed)):
            return False
        if self.trigger_gap_m is not None and not (gap_to_ego > self.trigger_gap_m):
            return False
        return True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["derived"] = {
            "desired_headway_formula": ("headway_scale * (1.6 * speed) + headway_standstill_m"),
            "desired_headway_at_v15_m": self.desired_headway(15.0),
            "yield_zone_formula": "yield_zone_scale * (2.0 * speed + 6.0)",
            "yield_zone_at_v15_m": self.yield_zone_m(15.0),
            "effective_trigger_gap_m": self.effective_trigger_gap_m,
        }
        return d


# --------------------------------------------------------------------------- #
# 机制表
# --------------------------------------------------------------------------- #
REGIMES: Dict[str, RegimeParams] = {
    # ---- 主 A–D（协议 §2.2 / 交接 §6.2）----
    "A": RegimeParams(
        regime_id="A",
        role="main_stream",
        description="基础让行（参考基线原样）",
        yield_gain=BASE_YIELD_GAIN_A,
        headway_gain=BASE_HEADWAY_GAIN,
        yield_gain_scale_vs_A=1.0,
        trigger_scale_vs_A=None,
        notes=(
            "与 reference/charter_v1/src/env/regimes.py 的 REGIMES['A'] 完全一致："
            "yield_gain=1.2、headway_gain=0.5、headway_scale=1.0、无附加触发门。"
            "让行开启完全由可观测 intent 决定，其起点为 gap_to_ego > -10.0 m。"
        ),
    ),
    "B": RegimeParams(
        regime_id="B",
        role="main_stream",
        description="不主动让行（仅让行增益置 0）",
        yield_gain=0.0,
        headway_gain=BASE_HEADWAY_GAIN,
        yield_gain_scale_vs_A=0.0,
        trigger_scale_vs_A=None,
        notes=(
            "与参考 REGIMES['B'] 完全一致：yield_gain=0.0，其余跟驰与物理约束同 A。"
            "B 车辆不会故意撞击自车（follow 项与 max_decel 上界保持）。"
        ),
    ),
    "C": RegimeParams(
        regime_id="C",
        role="main_stream",
        description="较晚让行（让行触发门 0.65×A，幅度与让行区同 A）",
        yield_gain=BASE_YIELD_GAIN_A,
        headway_gain=BASE_HEADWAY_GAIN,
        yield_zone_scale=1.0,
        trigger_gap_m=C_TRIGGER_GATE_M,
        yield_gain_scale_vs_A=1.0,
        trigger_scale_vs_A=C_TRIGGER_SCALE_VS_A,
        notes=(
            "交接 §6.2 修订语义：不缩放让行区（原 0.65×zone 在 v=15、g=-5 时反而使响应更强），"
            "改为触发门 gap_to_ego > -6.5 m 才让行。 -6.5 = 0.65 × (-10.0)，"
            "即协议原定 0.65 系数作用到触发起点上。门值是开发候选值，不是已验证驾驶参数。"
        ),
    ),
    "D": RegimeParams(
        regime_id="D",
        role="main_stream",
        description="较保守跟驰（期望 headway 时间项 1.25×，静止距离不变）",
        yield_gain=BASE_YIELD_GAIN_A,
        headway_gain=BASE_HEADWAY_GAIN,
        headway_scale=1.25,
        headway_standstill_m=HEADWAY_STANDSTILL_M,
        yield_gain_scale_vs_A=1.0,
        trigger_scale_vs_A=None,
        notes=(
            "desired_headway(s) = 1.25*(1.6 s) + 4.0（v=15 时 34.0 m，A 为 28.0 m）。"
            "静止距离 4.0 m 不变；若改成整体距离倍率 1.25*(1.6s+4) 则含义不同（静止距离变为 5.0 m），"
            "本实现不采用该变体。"
        ),
    ),
    # ---- 探针机制（协议 §9.2；永不进入 A–D 主流）----
    "P1": RegimeParams(
        regime_id="P1",
        role="probe",
        description="探针 1：较弱让行 + 较早触发门 + 同 A 跟驰",
        yield_gain=0.60 * BASE_YIELD_GAIN_A,      # 0.72
        headway_gain=BASE_HEADWAY_GAIN,
        headway_scale=1.00,
        trigger_gap_m=0.80 * A_EFFECTIVE_TRIGGER_GAP_M,   # -8.0
        yield_gain_scale_vs_A=0.60,
        trigger_scale_vs_A=0.80,
        notes="协议 §9.2 表：yield 0.60、trigger 0.80、headway 1.00（相对 A）。",
    ),
    "P2": RegimeParams(
        regime_id="P2",
        role="probe",
        description="探针 2：略弱让行 + 与 A 同触发 + 较保守跟驰",
        yield_gain=0.90 * BASE_YIELD_GAIN_A,      # 1.08
        headway_gain=BASE_HEADWAY_GAIN,
        headway_scale=1.15,
        trigger_gap_m=1.00 * A_EFFECTIVE_TRIGGER_GAP_M,   # -10.0
        yield_gain_scale_vs_A=0.90,
        trigger_scale_vs_A=1.00,
        notes=(
            "协议 §9.2 表：yield 0.90、trigger 1.00、headway 1.15（相对 A）。"
            "trigger_scale=1.00 → 门与 intent 起点重合，闭环行为上等价于'无门'。"
        ),
    ),
    "Pdev": RegimeParams(
        regime_id="Pdev",
        role="probe_dev",
        description="开发用近邻机制（仅用于确定探针学习率/预算，不用于正式 P1/P2 结果）",
        yield_gain=0.75 * BASE_YIELD_GAIN_A,      # 0.90
        headway_gain=BASE_HEADWAY_GAIN,
        headway_scale=1.08,
        trigger_gap_m=0.90 * A_EFFECTIVE_TRIGGER_GAP_M,   # -9.0
        yield_gain_scale_vs_A=0.75,
        trigger_scale_vs_A=0.90,
        notes=(
            "P1/P2 之间的内插点（yield 0.75、trigger 0.90、headway 1.08），"
            "用于开发阶段估计探针适应曲线形态与预算；正式 P1/P2 实例不得参与选超参数。"
        ),
    ),
}

MAIN_REGIME_IDS: Tuple[str, ...] = ("A", "B", "C", "D")
PROBE_REGIME_IDS: Tuple[str, ...] = ("P1", "P2")
DEV_PROBE_REGIME_ID: str = "Pdev"
ALL_REGIME_IDS: Tuple[str, ...] = MAIN_REGIME_IDS + PROBE_REGIME_IDS + (DEV_PROBE_REGIME_ID,)


def get(regime: str) -> RegimeParams:
    if regime not in REGIMES:
        raise KeyError(f"未知机制 {regime!r}；可用：{sorted(REGIMES)}")
    return REGIMES[regime]


def desired_headway(speed: float, regime: str = "A") -> float:
    """期望车头间距（m）。A 时等价于参考基线的 `1.6*speed + 4.0`。"""
    return get(regime).desired_headway(speed)


def yield_zone_m(speed: float, regime: str = "A") -> float:
    """让行判断的纵向间隙阈值（m）。E4 全部机制等于参考基线的 `2.0*speed + 6.0`。"""
    return get(regime).yield_zone_m(speed)


def main_lane_accel(regime: str, gap_to_ego: float, ego_merge_intent: float,
                    headway_to_front: float, speed: float) -> float:
    """主路（trailing）车纵向加速度（m/s^2）。

    与参考 `regimes.main_lane_accel` 语义一致；A/B 逐位相同。

    - `gap_to_ego = x_ego - x_trail`（>0 表示自车在 trailing 前方；沿用参考参考点距离约定）
    - `ego_merge_intent ∈ [0,1]`：自车是否已进入并线意图区（环境按位置确定性推导）
    - `headway_to_front = x_lead - x_trail`
    - `speed = v_trail`
    """
    p = get(regime)
    follow = p.headway_gain * (headway_to_front - p.desired_headway(speed))
    yield_term = 0.0
    if p.yield_active(gap_to_ego, ego_merge_intent, speed):
        zone = p.yield_zone_m(speed)
        yield_term = -p.yield_gain * ego_merge_intent * (1.0 - gap_to_ego / zone)
    accel = follow + yield_term
    return float(min(max(accel, -p.max_decel), p.max_accel))


def yield_term_only(regime: str, gap_to_ego: float, ego_merge_intent: float,
                    speed: float) -> float:
    """只返回让行项（供开发诊断/测试使用；不含跟驰与裁剪）。"""
    p = get(regime)
    if not p.yield_active(gap_to_ego, ego_merge_intent, speed):
        return 0.0
    zone = p.yield_zone_m(speed)
    return float(-p.yield_gain * ego_merge_intent * (1.0 - gap_to_ego / zone))


def follow_term_only(regime: str, headway_to_front: float, speed: float) -> float:
    """只返回跟驰项（供开发诊断/测试使用；不含让行与裁剪）。"""
    p = get(regime)
    return float(p.headway_gain * (headway_to_front - p.desired_headway(speed)))


# --------------------------------------------------------------------------- #
# 来源基线与登记表导出
# --------------------------------------------------------------------------- #
_THIS_DIR = Path(__file__).resolve()
E4_ROOT = _THIS_DIR.parents[1]                      # extensions/e4_long_wm_v1
EXTENSIONS_ROOT = _THIS_DIR.parents[2]              # extensions/
REFERENCE_ROOT = EXTENSIONS_ROOT.parent / "reference" / "charter_v1"

REFERENCE_FILES: Tuple[str, ...] = (
    "src/env/regimes.py",
    "src/env/sumo_scenario.py",
    "src/env/toy_env.py",
    "src/model/planner.py",
    "src/config.py",
    "config/sumo/ramp_merge.net.xml",
    "config/sumo/ramp_merge.rou.xml",
    "config/sumo/ramp_merge.sumocfg",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reference_hashes(reference_root: Optional[Path] = None) -> Dict[str, str]:
    """对只读参考树逐文件取 SHA256（不修改参考树）。"""
    root = Path(reference_root) if reference_root is not None else REFERENCE_ROOT
    out: Dict[str, str] = {}
    for rel in REFERENCE_FILES:
        p = root / rel
        out[rel] = sha256_file(p) if p.exists() else "MISSING"
    return out


def formula_registry() -> Dict[str, object]:
    """公式与语义的机器可读登记（regime_registry.json 的骨架）。"""
    return {
        "schema": "e4_regime_registry/1",
        "protocol": "E4-LONG-WM-DESIGN-v1.0",
        "handoff": "E3_E4_Test_Machine_Engineering_Handoff.md (REMOTE-HANDOFF-v1.0)",
        "status": "DEVELOPMENT_RESOLVED_NOT_FROZEN",
        "writing_authorized": False,
        "observation_convention": {
            "obs": ["x_e", "v_e", "l_e", "gap_trail", "v_trail", "gap_lead", "v_lead", "intent"],
            "gap_trail": "x_ego - x_trail (reference-point distance, NOT bumper-to-bumper)",
            "gap_lead": "x_lead - x_ego (reference-point distance, NOT bumper-to-bumper)",
            "gap_to_ego_in_response": "x_ego - x_trail (>0 means ego ahead of the trailing vehicle)",
            "intent_rule": "1.0 if (l_e < 1.0 and (x_trail - x_ego) < APPROACH_M) else 0.0",
            "intent_onset_gap_m": A_EFFECTIVE_TRIGGER_GAP_M,
        },
        "formulas": {
            "follow": "headway_gain * (headway_to_front - desired_headway(speed))",
            "desired_headway": "headway_scale * (1.6 * speed) + headway_standstill_m",
            "yield_zone": "yield_zone_scale * (2.0 * speed + 6.0)",
            "yield_term": ("-yield_gain * ego_merge_intent * (1 - gap_to_ego / yield_zone(speed))"
                           " if (intent > 0.5 and gap_to_ego < yield_zone(speed)"
                           " and (trigger_gap_m is None or gap_to_ego > trigger_gap_m)) else 0.0"),
            "accel": "clip(follow + yield_term, -max_decel, +max_accel)",
            "trigger_semantics": (
                "trigger_gap_m = trigger_scale_vs_A * (-APPROACH_M); the yield term is gated ON"
                " only when gap_to_ego > trigger_gap_m. This is the handoff §6.2 revision: the"
                " trigger is gated, the yield zone is never scaled."
            ),
        },
        "reference_baseline": {
            "root": str(REFERENCE_ROOT),
            "files_sha256": reference_hashes(),
            "baseline_A": {"yield_gain": BASE_YIELD_GAIN_A, "headway_gain": BASE_HEADWAY_GAIN,
                           "desired_headway": "1.6*speed + 4.0", "yield_zone": "2.0*speed + 6.0"},
            "baseline_B": {"yield_gain": 0.0, "headway_gain": BASE_HEADWAY_GAIN},
        },
        "regimes": {rid: REGIMES[rid].to_dict() for rid in ALL_REGIME_IDS},
        "documented_design_flaw_fixed": {
            "original_proposal": "regime C = yield zone scaled by 0.65, labelled 'later yielding'",
            "counterexample": ("at v=15, gap_to_ego=-5: A yields -1.2*(1-(-5)/36) = -1.3667;"
                               " zone-scaled C yields -1.2*(1-(-5)/23.4) = -1.4564, i.e. STRONGER"),
            "revision": ("keep A/B, keep the observable intent and the original yield magnitude,"
                         " and add an explicit trigger gate gap_to_ego > -6.5 m on the trailing"
                         " vehicle response (handoff §6.2 default revision)"),
            "revision_value_origin": ("-6.5 = 0.65 * (-10.0): the protocol's own 0.65 factor applied"
                                      " to the trigger onset instead of the zone"),
        },
    }


def export_registry(path: str | Path, evidence: Optional[dict] = None) -> dict:
    """写出 `protocol/regime_registry.json`（无 TBD 字段）。"""
    reg = formula_registry()
    reg["development_evidence"] = evidence if evidence is not None else {
        "status": "NOT_RUN",
        "note": "run scripts/develop.py to populate development evidence",
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    return reg


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="导出 E4 机制登记表")
    ap.add_argument("--out", default=str(E4_ROOT / "protocol" / "regime_registry.json"))
    ap.add_argument("--evidence", default=None, help="开发证据 JSON 路径（可选）")
    args = ap.parse_args()
    ev = json.loads(Path(args.evidence).read_text(encoding="utf-8")) if args.evidence else None
    d = export_registry(args.out, ev)
    print(f"wrote {args.out} with {len(d['regimes'])} regimes")
