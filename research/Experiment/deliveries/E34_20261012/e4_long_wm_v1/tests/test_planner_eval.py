"""规划器与评价统计：候选数、代价语义、手算 AULC/年龄差/ΔP、配对乱序不变。"""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import (BOOTSTRAP_RNG, PROBE_U, PROBE_UPDATE_POINTS, age_difference,
                          aulc_from_errors, closed_loop_metrics, curve_summary, delta_P,
                          delta_P_by_pair, e_gap, paired_age_difference,
                          paired_seed_bundle_bootstrap, paired_rows, trapezoid_aulc,
                          trajectory_gap_error)
from src.planner import (EXPECTED_N_PROFILES, INCLUDE_START_POINT, PROFILE_GROUP_COUNTS, Planner,
                         PlannerConfig, cost_from_gaps, planner_registry)
from src.rssm import ModelConfig, build_model
from src.sumo_env import I_XL, I_XT

from util import collect_segments


# --------------------------------------------------------------------------- #
# 规划器
# --------------------------------------------------------------------------- #
def test_resolved_candidate_count_is_20_from_source_structure():
    pl = Planner(PlannerConfig())
    assert pl.n_profiles == EXPECTED_N_PROFILES == 20
    assert pl.group_counts() == PROFILE_GROUP_COUNTS == {
        "constant_accel": 7, "wait_then_accel": 9, "accel_then_cruise": 4}
    assert pl.switch == 6                                  # max(1, int(15*0.4))
    assert pl.cfg.horizon == 15
    seqs = pl.candidate_action_seqs()
    assert seqs.shape == (20, 15, 1)
    for i, p in enumerate(pl.profiles):
        assert np.allclose(seqs[i, :6, 0], p.a1)
        assert np.allclose(seqs[i, 6:, 0], p.a2)
    reg = planner_registry()
    assert reg["handoff_claim_matches_source"] is True
    assert reg["n_profiles_resolved_from_source"] == 20
    assert reg["old_config_n_candidates_meaning"]
    # 7 个"基础恒定加速度"候选的 comfort = |a|，时域整段同值
    for i in range(7):
        assert pl.profiles[i].a1 == pl.profiles[i].a2
        assert pl.profiles[i].comfort == pytest.approx(abs(pl.profiles[i].a1))


def test_cost_function_includes_start_point():
    assert INCLUDE_START_POINT is True
    cfg = PlannerConfig()
    # 起点间隙已经违规 → safety 必须反映起点
    gap = np.array([1.0, 10.0, 10.0])
    lead = np.array([20.0, 20.0, 20.0])
    c_with_start = cost_from_gaps(gap, lead, 0.0, cfg)
    assert c_with_start >= (3.0 - 1.0)
    gap_ok = np.array([10.0, 10.0, 10.0])
    lead_ok = np.array([10.0, 10.0, 10.0])
    assert cost_from_gaps(gap_ok, lead_ok, 0.0, cfg) == pytest.approx(0.0)
    # 起点安全违规仍然计入（safety 是**全时域**最大值，包含起点）
    assert cost_from_gaps(np.array([1.0, 10.0, 10.0]), lead_ok, 0.0, cfg) == pytest.approx(2.0)
    # 终点居中项：gap_trail[-1] 与 gap_lead[-1] 越接近越小
    centred = cost_from_gaps(np.array([10.0, 10.0, 10.0]), np.array([10.0, 10.0, 10.0]), 0.0, cfg)
    off = cost_from_gaps(np.array([10.0, 10.0, 4.0]), np.array([10.0, 10.0, 10.0]), 0.0, cfg)
    assert off > centred
    assert off == pytest.approx(0.5 * abs((4.0 - 10.0) / 2.0))
    # 追尾（gap<=0）额外 +5*safety 权重
    crash = cost_from_gaps(np.array([10.0, 0.0, 0.0]), lead_ok, 0.0, cfg)
    assert crash >= 5.0
    # comfort 只按 0.1 权重线性叠加
    assert cost_from_gaps(gap_ok, lead_ok, 2.0, cfg) == pytest.approx(0.2)


def test_planner_uses_particle_mean_trajectory():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    model = build_model(ModelConfig.small(), None, seed=0)
    obs_hist = np.asarray(segs[0].obs[:11], dtype=np.float32)
    act_hist = np.asarray(segs[0].actions[:10], dtype=np.float32)
    pl = Planner(PlannerConfig())
    out = pl.plan(model, obs_hist, act_hist, eval_id=3)
    manual = pl.costs_from_prediction(out["mean_traj"])
    assert np.allclose(out["costs"], manual)
    assert out["best_index"] == int(np.argmin(manual))
    assert out["best_first_action"] == pytest.approx(pl.profiles[out["best_index"]].a1)
    # 逐候选对拍：同一 eval_id 下单个候选与批量结果一致
    cand = pl.candidate_action_seqs()
    single = model.predict_candidates(obs_hist, act_hist, cand[5:6], 8, eval_id=3,
                                      candidate_ids=[5])
    batch = model.predict_candidates(obs_hist, act_hist, cand, 8, eval_id=3)
    assert np.allclose(single["mean_traj"][0], batch["mean_traj"][5], atol=1e-6)


# --------------------------------------------------------------------------- #
# E_gap 聚合
# --------------------------------------------------------------------------- #
def test_e_gap_hierarchy_equal_weights():
    # episode 0 有 3 个 origin 误差 1.0；episode 1 只有 1 个 origin 误差 3.0
    # origin 在 episode 内等权 → episode 均值 1.0 与 3.0 → 机制均值 2.0
    errs = [1.0, 1.0, 1.0, 3.0]
    eps = [0, 0, 0, 1]
    regs = ["A"] * 4
    out = e_gap(errs, eps, regs)
    assert out["E_gap"] == pytest.approx(2.0)
    # 两个机制等权：A 的 episode 均值 1.0，B 的 episode 均值 3.0 → 2.0
    out2 = e_gap([1.0, 3.0, 3.0], [0, 1, 1], ["A", "B", "B"])
    assert out2["E_gap"] == pytest.approx((1.0 + 3.0) / 2.0)
    assert out2["per_regime_E_gap"] == {"A": 1.0, "B": 3.0}


def test_trajectory_gap_error_ignores_start_and_weights_gaps_equally():
    true = np.zeros((16, 8))
    pred = np.zeros((16, 8))
    pred[1:, I_XT] = 2.0
    pred[1:, I_XL] = -4.0
    true[1:, I_XT] = 0.0
    true[1:, I_XL] = 0.0
    pred[0, I_XT] = 999.0            # 起点差异不计入误差
    out = trajectory_gap_error(pred, true, 15)
    assert out["abs_trail"] == pytest.approx(2.0)
    assert out["abs_lead"] == pytest.approx(4.0)
    assert out["gap_mae"] == pytest.approx(3.0)
    # 有效未来步更短时只算有效部分
    pred2 = np.zeros((16, 8))
    pred2[1:6, I_XT] = 1.0
    pred2[6:, I_XT] = 100.0
    out2 = trajectory_gap_error(pred2, true, 5)
    assert out2["n_steps"] == 5 and out2["abs_trail"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# AULC / 年龄差 / ΔP：手算可复算
# --------------------------------------------------------------------------- #
def test_aulc_hand_computable():
    # 常数曲线 → AULC = 常数
    assert aulc_from_errors([2.0] * 5) == pytest.approx(2.0)
    # 线性曲线 E(u) = a + b u → 梯形精确 → AULC = a + b*U/2
    a, b = 3.0, 0.004
    errs = [a + b * u for u in PROBE_UPDATE_POINTS]
    assert aulc_from_errors(errs) == pytest.approx(a + b * PROBE_U / 2)
    # 手算分段：点 (0,0),(50,1),(100,3),(250,3),(500,3)
    errs = [0.0, 1.0, 3.0, 3.0, 3.0]
    integral = (0.5 * (0 + 1) * 50 + 0.5 * (1 + 3) * 50 + 0.5 * (3 + 3) * 150
                + 0.5 * (3 + 3) * 250)
    assert aulc_from_errors(errs) == pytest.approx(integral / 500.0)
    s = curve_summary(errs)
    assert s["E_start"] == 0.0 and s["E_end"] == 3.0 and s["absolute_improvement"] == -3.0
    with pytest.raises(ValueError):
        aulc_from_errors([1.0, 2.0])


def test_age_difference_and_delta_P_sign_convention():
    # C_{m,20} - C_{m,0}
    assert age_difference(5.0, 4.0) == pytest.approx(1.0)
    # ΔP = D_R - D_C；D_R 更大 → 正值 → 有利 CBP
    assert delta_P(1.0, 0.4) == pytest.approx(0.6)
    assert delta_P(0.4, 1.0) < 0


def test_paired_bootstrap_reproduces_and_is_seed_stable():
    by_seed = {81001: 0.5, 81002: 0.7, 81003: 0.6, 81004: 0.55, 81005: 0.65}
    out = paired_seed_bundle_bootstrap(by_seed, resamples=200)
    assert out["point_estimate"] == pytest.approx(np.mean(list(by_seed.values())))
    assert out["ci_low"] <= out["point_estimate"] <= out["ci_high"]
    assert out["rng"] == BOOTSTRAP_RNG and out["n_bundles"] == 5
    again = paired_seed_bundle_bootstrap(dict(reversed(list(by_seed.items()))), resamples=200)
    assert again["ci_low"] == out["ci_low"] and again["ci_high"] == out["ci_high"]


def _rows():
    rows = []
    for seed in (81001, 81002):
        for order in ("O1", "O2"):
            for probe in ("P1", "P2"):
                for method, base, late in (("Reservoir", 4.0, 5.0),
                                           ("ReservoirCBPInspired", 4.0, 4.4)):
                    for age, val in ((0, base), (20, late)):
                        rows.append({"seed": seed, "order": order, "probe": probe,
                                     "method": method, "age": age, "aulc": val,
                                     "seed_tag": f"{seed}-{order}-{probe}-{method}"})
    return rows


def test_paired_age_difference_and_delta_P_on_built_rows():
    rows = _rows()
    da = paired_age_difference(rows, "Reservoir")
    db = paired_age_difference(rows, "ReservoirCBPInspired")
    assert set(da) == set(db) == {(81001, "O1", "P1"), (81001, "O1", "P2"),
                                  (81001, "O2", "P1"), (81001, "O2", "P2"),
                                  (81002, "O1", "P1"), (81002, "O1", "P2"),
                                  (81002, "O2", "P1"), (81002, "O2", "P2")}
    assert all(v == pytest.approx(1.0) for v in da.values())
    assert all(v == pytest.approx(0.4) for v in db.values())
    dp = delta_P_by_pair(rows)
    assert all(v == pytest.approx(0.6) for v in dp.values())


def test_paired_id_shuffling_does_not_change_results():
    rows = _rows()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(rows))
    shuffled = [rows[int(i)] for i in perm]
    a = paired_age_difference(rows, "Reservoir")
    b = paired_age_difference(shuffled, "Reservoir")
    assert a == b
    assert delta_P_by_pair(rows) == delta_P_by_pair(shuffled)
    assert paired_rows(rows) == paired_rows(shuffled)


def test_missing_pair_raises():
    rows = [r for r in _rows() if not (r["method"] == "Reservoir" and r["age"] == 20
                                       and r["seed"] == 81001)]
    with pytest.raises(KeyError):
        paired_age_difference(rows, "Reservoir")


def test_closed_loop_metrics_separate_denominators():
    recs = [
        {"merged": True, "collision": False, "tailgate": False, "timeout": False,
         "abnormal_removal": False, "commands_constrained": 0},
        {"merged": False, "collision": True, "tailgate": True, "timeout": False,
         "abnormal_removal": False, "commands_constrained": 2},
        {"merged": False, "collision": False, "tailgate": False, "timeout": True,
         "abnormal_removal": False, "commands_constrained": 0, "collector_cutoff": True},
        {"merged": False, "collision": False, "tailgate": False, "timeout": False,
         "abnormal_removal": True, "commands_constrained": 1},
    ]
    m = closed_loop_metrics(recs)
    assert m["n_total"] == 4.0 and m["n_merged"] == 1.0
    assert m["success_ratio"] == pytest.approx(0.25)
    assert m["collision_ratio"] == pytest.approx(0.25)
    assert m["tailgate_ratio"] == pytest.approx(0.25)
    assert m["timeout_ratio"] == pytest.approx(0.25)
    assert m["abnormal_removal_ratio"] == pytest.approx(0.25)
    assert m["command_constrained_ratio"] == pytest.approx(0.5)
    assert m["collector_cutoff_ratio"] == pytest.approx(0.25)
    # 成功不掩盖同段违例：第一条成功且无违例，第二条同时计入碰撞与贴尾
    assert m["n_collision"] == 1.0 and m["n_tailgate"] == 1.0


def test_trapezoid_matches_manual_for_irregular_grid():
    u = [0, 10, 30]
    e = [1.0, 2.0, 5.0]
    integral = 0.5 * (1 + 2) * 10 + 0.5 * (2 + 5) * 20
    assert trapezoid_aulc(u, e, U=30) == pytest.approx(integral / 30.0)
