"""机制（regime）正确性：A/B 与参考基线一致；C/D 语义正确且真实可分辨。

对应协议 §2.2/§2.4 与交接 §6.2，以及 E4 最小正确性测试表中的"机制响应"一项。
"""
from __future__ import annotations

import numpy as np
import pytest

from src import regimes
from src.sumo_env import I_INTENT, I_VT, I_XT, InitCondition, make_env

from util import collect_segments  # noqa: F401  (确保工具模块被加载)

SPEEDS = (4.0, 10.0, 15.0, 22.0)
GAPS = (-16.0, -12.0, -10.0, -9.0, -8.0, -7.0, -6.5, -6.0, -3.0, 0.0, 8.0, 20.0, 40.0)
HEADWAY = 30.0

# 能真正进入 intent 窗口的共同前缀（开发核验确定；见 protocol/dev_evidence.json）
APPROACH_PREFIX = (1.5,) * 20 + (0.0,) * 40
SHARED_INITS = (
    InitCondition(initial_gap=12.0, relative_speed=-3.0, main_speed=12.0, seed=0),
    InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0),
    InitCondition(initial_gap=22.0, relative_speed=0.0, main_speed=16.0, seed=0),
)
MAIN = ("A", "B", "C", "D")


# --------------------------------------------------------------------------- #
# 与只读参考基线的 parity
# --------------------------------------------------------------------------- #
def test_A_and_B_bitwise_match_reference():
    """A/B 必须与 reference/charter_v1 的 regimes.main_lane_accel 逐位一致。"""
    from charter_v1.src.env import regimes as ref

    assert ref.REGIMES["A"].yield_gain == regimes.get("A").yield_gain
    assert ref.REGIMES["B"].yield_gain == regimes.get("B").yield_gain
    assert ref.REGIMES["A"].headway_gain == regimes.get("A").headway_gain

    worst = 0.0
    for rid in ("A", "B"):
        for v in SPEEDS:
            for g in GAPS:
                for intent in (0.0, 0.5, 0.5000001, 1.0):
                    for headway in (10.0, 28.0, 32.0, 60.0):
                        a_ref = ref.main_lane_accel(rid, g, intent, headway, v)
                        a_e4 = regimes.main_lane_accel(rid, g, intent, headway, v)
                        worst = max(worst, abs(a_ref - a_e4))
    assert worst == 0.0, f"A/B 与参考基线存在偏差 {worst}"


def test_reference_headway_and_zone_formulas_preserved():
    from charter_v1.src.env import regimes as ref
    for v in SPEEDS:
        assert regimes.desired_headway(v, "A") == ref._desired_headway(v)
        assert regimes.yield_zone_m(v, "A") == ref._yield_zone_m(v)
        assert regimes.yield_zone_m(v, "C") == ref._yield_zone_m(v)   # E4 不缩放让行区
        assert regimes.yield_zone_m(v, "D") == ref._yield_zone_m(v)


# --------------------------------------------------------------------------- #
# 四个机制的真实差别与非饱和
# --------------------------------------------------------------------------- #
def _response_table():
    """主网格：headway 取 A 的期望 headway（follow 项≈0），让让行项的差别暴露出来。"""
    out = {}
    for rid in regimes.ALL_REGIME_IDS:
        out[rid] = np.array([regimes.main_lane_accel(rid, g, 1.0, 1.6 * v + 4.0, v)
                             for v in SPEEDS for g in GAPS])
    return out


def _response_table_fixed_headway(headway: float = 30.0):
    return {rid: np.array([regimes.main_lane_accel(rid, g, 1.0, headway, v)
                           for v in SPEEDS for g in GAPS])
            for rid in regimes.ALL_REGIME_IDS}


def test_all_regimes_pairwise_differ_and_not_saturated():
    # (1) 共同网格（A 的平衡 headway，follow≈0）：机制差别必须在响应上真实可见
    tab = _response_table()
    for i, a in enumerate(regimes.ALL_REGIME_IDS):
        for b in regimes.ALL_REGIME_IDS[i + 1:]:
            assert np.max(np.abs(tab[a] - tab[b])) > 1e-3, f"{a} 与 {b} 响应完全相同"
    # (2) 每个机制在自己的平衡 headway 上不应被裁剪边界抹平
    for rid in regimes.ALL_REGIME_IDS:
        p = regimes.get(rid)
        own = np.array([regimes.main_lane_accel(rid, g, 1.0, p.desired_headway(v), v)
                        for v in SPEEDS for g in GAPS])
        sat = float(np.mean(np.isclose(own, p.max_accel, atol=1e-9)
                            | np.isclose(own, -p.max_decel, atol=1e-9)))
        assert sat < 0.25, f"{rid} 在自身平衡 headway 上有 {sat:.0%} 落在裁剪边界"
    # (3) 大 headway（follow 项强正）被裁剪是共享跟驰规则的结果，不是机制差别被抹平
    wide = _response_table_fixed_headway(30.0)
    assert np.max(np.abs(wide["A"] - wide["C"])) > 1e-3
    assert np.max(np.abs(wide["A"] - wide["D"])) > 1e-3


def test_D_headway_scale_is_time_term_multiplier():
    p = regimes.get("D")
    assert p.headway_scale == pytest.approx(1.25)
    for v in SPEEDS:
        assert p.desired_headway(v) == pytest.approx(1.25 * (1.6 * v) + 4.0)
        # 静止距离不变：整体距离倍率会给出 1.25*(1.6v+4)，本实现必须不是那个
        assert p.desired_headway(v) != pytest.approx(1.25 * (1.6 * v + 4.0))
    assert p.desired_headway(0.0) == pytest.approx(4.0)


def test_C_never_stronger_than_A():
    """C 的让行幅度逐点不超过 A（不是"更强"）。"""
    for v in SPEEDS:
        for g in GAPS:
            ya = regimes.yield_term_only("A", g, 1.0, v)
            yc = regimes.yield_term_only("C", g, 1.0, v)
            assert abs(yc) <= abs(ya) + 1e-12, (v, g, ya, yc)


def test_C_is_later_than_A_and_B_never_yields():
    """C 的触发门更紧：在 gap ∈ (gate, -10] 窗口 A 让行、C 完全不让。"""
    gate = regimes.C_TRIGGER_GATE_M
    a_onset = regimes.A_EFFECTIVE_TRIGGER_GAP_M
    assert gate == pytest.approx(-6.5)
    assert regimes.C_TRIGGER_SCALE_VS_A == pytest.approx(0.65)
    assert gate > a_onset, "C 的触发门必须比 A 的有效起点更靠后（gap 更接近 0）"
    for g in (-10.0, -9.5, -8.0, -7.0, -6.6):
        assert abs(regimes.yield_term_only("A", g, 1.0, 15.0)) > 1e-6
        assert regimes.yield_term_only("C", g, 1.0, 15.0) == 0.0
    for g in (-6.4, -5.0, 0.0):
        assert regimes.yield_term_only("C", g, 1.0, 15.0) < 0.0
    for v in SPEEDS:
        for g in GAPS:
            assert regimes.yield_term_only("B", g, 1.0, v) == 0.0


def test_documented_flaw_zone_scaling_would_be_stronger():
    """数值复现被修正的设计缺口：zone×0.65 在 v=15、g=-5 时响应更强。"""
    v, g = 15.0, -5.0
    zone = regimes.yield_zone_m(v, "A")
    y_a = -1.2 * (1.0 - g / zone)
    y_scaled = -1.2 * (1.0 - g / (0.65 * zone))
    assert abs(y_scaled) > abs(y_a)          # 更强，不是更晚
    assert regimes.yield_term_only("C", g, 1.0, v) == pytest.approx(y_a)   # 实现选择 A 的幅度
    assert regimes.get("C").yield_zone_scale == 1.0


def test_probe_trigger_field_uses_same_semantics():
    """P1/P2/Pdev 的 trigger 字段按同一新语义解析（绝不一处乘 zone、一处改 intent）。"""
    for rid, scale in (("P1", 0.80), ("P2", 1.00), ("Pdev", 0.90)):
        p = regimes.get(rid)
        assert p.trigger_scale_vs_A == pytest.approx(scale)
        assert p.trigger_gap_m == pytest.approx(scale * regimes.A_EFFECTIVE_TRIGGER_GAP_M)
        assert p.yield_zone_scale == 1.0
    assert regimes.get("P1").yield_gain == pytest.approx(0.60 * 1.2)
    assert regimes.get("P2").yield_gain == pytest.approx(0.90 * 1.2)
    assert regimes.get("P2").headway_scale == pytest.approx(1.15)
    assert regimes.get("P1").headway_scale == pytest.approx(1.00)
    # P2 的 trigger_scale=1.00 → 门与 intent 起点重合
    assert regimes.get("P2").trigger_gap_m == pytest.approx(regimes.A_EFFECTIVE_TRIGGER_GAP_M)
    for rid in regimes.ALL_REGIME_IDS:
        p = regimes.get(rid)
        if p.trigger_gap_m is not None:
            assert p.trigger_gap_m >= regimes.A_EFFECTIVE_TRIGGER_GAP_M - 1e-12, \
                f"{rid} 的触发门比 A 更早，那不是'较晚让行'"


# --------------------------------------------------------------------------- #
# 闭环：共同初态 + 共同动作前缀
# --------------------------------------------------------------------------- #
def _traces(backend: str = "toy"):
    env = make_env(backend, regime="A")
    out = {}
    for init in SHARED_INITS:
        per = {}
        for rid in MAIN:
            env.reset(rid, init)
            rows = []
            for a in APPROACH_PREFIX:
                obs, done, info = env.step(a)
                rows.append([float(obs[I_XT]), float(obs[I_VT]), float(obs[I_INTENT])])
                if done:
                    break
            per[rid] = np.asarray(rows)
        out[init.initial_gap] = per
    env.close()
    return out


def _onset(rows, rid):
    for k, (gap, v_t, intent) in enumerate(rows):
        if abs(regimes.yield_term_only(rid, gap, intent, v_t)) > 1e-12:
            return k, float(gap)
    return None


def _first_div(a: np.ndarray, b: np.ndarray) -> int:
    L = min(a.shape[0], b.shape[0])
    d = np.max(np.abs(a[:L] - b[:L]), axis=1)
    nz = np.nonzero(d > 1e-9)[0]
    return int(nz[0]) if nz.size else -1


def test_closed_loop_regimes_differ_on_shared_prefix():
    """共同初态 + 共同动作前缀下 A/B/C/D 必须真实可分辨（不是同一个响应）。"""
    tr = _traces()
    for gap0, per in tr.items():
        L = min(t.shape[0] for t in per.values())
        assert L >= 15, f"init gap={gap0} 的公共前缀过短（{L}）"
        for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D")):
            d = float(np.max(np.abs(per[a][:L] - per[b][:L])))
            assert d > 1e-6, f"init gap={gap0}: {a} 与 {b} 在共同前缀上完全相同"


def test_closed_loop_C_behaves_like_B_until_gate_opens():
    """C 的门未开之前必须与 B（不让行）完全一致——这正是"更晚"的可观测含义。"""
    tr = _traces()
    for gap0, per in tr.items():
        onset_c = _onset(per["C"], "C")
        first = _first_div(per["B"], per["C"])
        if first < 0:
            continue                      # 门在整个窗口内都没开 → C 全程等同 B
        assert onset_c is not None
        assert first >= onset_c[0], (
            f"init gap={gap0}: C 在门开启前就与 B 分歧（首分歧 {first} < 门开启 {onset_c[0]}）")


def test_closed_loop_C_yields_later_than_A():
    tr = _traces()
    for gap0, per in tr.items():
        onsets = {rid: _onset(per[rid], rid) for rid in MAIN}
        assert onsets["B"] is None, f"init gap={gap0}: B 不应让行"
        assert onsets["A"] is not None and onsets["C"] is not None
        assert onsets["C"][0] > onsets["A"][0], (
            f"init gap={gap0}: C 未比 A 更晚（A@{onsets['A']} C@{onsets['C']}）")
        # gap 为负；"更晚"= 开启时自车已更接近 trailing（gap 更接近 0）
        assert onsets["C"][1] > onsets["A"][1], (
            f"init gap={gap0}: C 的开启 gap 未更紧（{onsets['C'][1]} vs {onsets['A'][1]}）")


def test_registry_export_has_no_tbd(tmp_path):
    import json
    reg = regimes.export_registry(tmp_path / "regime_registry.json")
    txt = json.dumps(reg, ensure_ascii=False)
    assert "TBD" not in txt and "TODO" not in txt
    assert set(reg["regimes"]) == set(regimes.ALL_REGIME_IDS)
    for rid, entry in reg["regimes"].items():
        assert entry["derived"]["desired_headway_at_v15_m"] > 0
        assert entry["notes"]
    assert reg["reference_baseline"]["files_sha256"]["src/env/regimes.py"] != "MISSING"
    assert reg["documented_design_flaw_fixed"]["revision_value_origin"]
