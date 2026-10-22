"""E4 评价：E_gap、闭环行为指标、AULC/年龄差/ΔP 与配对统计。

协议 §8.3、§9.5、§11.2
----------------------
`E_gap`：每个 origin 对前后 gap 及**有效未来步**等权；origin 在 episode 内等权；
episode 在机制内等权。单位米。两个不同驾驶状态集合的误差不混成一列（面板固定）。

主可塑量（协议 §9.5）：

    C_{m,k,p} = (1/U) ∫_0^U E^{probe}_{m,k,p}(u) du         # 预定点梯形积分
    D_m       = C_{m,20} - C_{m,0}
    ΔP        = D_Reservoir - D_ReservoirCBP                # >0 有利 CBP

必须同时报告每条曲线的 E(0)、E(U)、绝对改善 E(0)−E(U)；AULC 不得单独解读。

统计（协议 §11.2）：10,000 次 **paired seed-bundle bootstrap**，RNG=91401，
整 seed bundle 重采（保留其 order/probe/age/method 与配对关系），order 与 probe 在 seed 内等权。
所有聚合先按 ID 排序，因此**输入行顺序（paired-ID 乱序）不影响结果**。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .replay import HISTORY_STEPS, OBS_DIM
from .sumo_env import I_XL, I_XT, I_INTENT, I_LE, I_VE, I_XE, InitCondition

# 协议 §9.4 规定的评分点
PROBE_UPDATE_POINTS: Tuple[int, ...] = (0, 50, 100, 250, 500)
PROBE_U: int = 500
PROBE_AGES: Tuple[int, ...] = (0, 4, 8, 12, 20)
FORMAL_SEEDS: Tuple[int, ...] = (81001, 81002, 81003, 81004, 81005)
BOOTSTRAP_RESAMPLES: int = 10_000
BOOTSTRAP_RNG: int = 91401


# --------------------------------------------------------------------------- #
# E_gap
# --------------------------------------------------------------------------- #
def trajectory_gap_error(pred_traj: np.ndarray, true_traj: np.ndarray,
                         n_future_valid: Optional[int] = None) -> Dict[str, float]:
    """单 origin 的 gap 误差（前后 gap 等权、有效未来步等权）。

    `pred_traj`/`true_traj`：(H+1, obs_dim)，第 0 行是起点（不计入误差）。
    """
    pred = np.asarray(pred_traj, dtype=np.float64)
    true = np.asarray(true_traj, dtype=np.float64)
    H = min(pred.shape[0], true.shape[0]) - 1
    if n_future_valid is not None:
        H = min(H, int(n_future_valid))
    if H <= 0:
        return {"abs_trail": float("nan"), "abs_lead": float("nan"), "gap_mae": float("nan"),
                "n_steps": 0}
    dt = pred[1:H + 1, I_XT] - true[1:H + 1, I_XT]
    dl = pred[1:H + 1, I_XL] - true[1:H + 1, I_XL]
    abs_t = float(np.mean(np.abs(dt)))
    abs_l = float(np.mean(np.abs(dl)))
    return {"abs_trail": abs_t, "abs_lead": abs_l,
            "gap_mae": float(0.5 * (abs_t + abs_l)), "n_steps": int(H)}


def e_gap(origin_errors: Sequence[float], episode_ids: Sequence[int],
          regimes: Sequence[str]) -> Dict[str, float]:
    """把 origin 级 gap 误差聚合成 E_gap（origin→episode→regime 逐级等权）。"""
    errs = np.asarray(origin_errors, dtype=np.float64)
    eps = np.asarray(episode_ids)
    regs = np.asarray(regimes)
    if errs.size == 0:
        return {"E_gap": float("nan"), "n_origins": 0, "n_episodes": 0, "n_regimes": 0}
    per_ep: Dict[Tuple[str, int], List[float]] = {}
    for e, ep, r in zip(errs, eps, regs):
        per_ep.setdefault((str(r), int(ep)), []).append(float(e))
    ep_means: Dict[str, List[float]] = {}
    for (r, _ep), vals in per_ep.items():
        ep_means.setdefault(r, []).append(float(np.mean(vals)))
    reg_means = [float(np.mean(v)) for v in ep_means.values()]
    return {"E_gap": float(np.mean(reg_means)), "n_origins": int(errs.size),
            "n_episodes": int(len(per_ep)), "n_regimes": int(len(ep_means)),
            "per_regime_E_gap": {k: float(np.mean(v)) for k, v in ep_means.items()}}


# --------------------------------------------------------------------------- #
# 闭环行为
# --------------------------------------------------------------------------- #
CLOSED_LOOP_KEYS: Tuple[str, ...] = ("total", "merged", "collision", "tailgate", "timeout",
                                     "abnormal_removal", "normal_arrival",
                                     "command_constrained", "collector_cutoff")


def closed_loop_metrics(records: Iterable[dict]) -> Dict[str, float]:
    """闭环行为：成功比例与各类违例**分别给分母**，成功不掩盖同段违例。"""
    counts = {k: 0 for k in CLOSED_LOOP_KEYS}
    for r in records:
        counts["total"] += 1
        if r.get("merged"):
            counts["merged"] += 1
        if r.get("collision"):
            counts["collision"] += 1
        if r.get("tailgate"):
            counts["tailgate"] += 1
        if r.get("timeout"):
            counts["timeout"] += 1
        if r.get("abnormal_removal"):
            counts["abnormal_removal"] += 1
        if r.get("normal_arrival"):
            counts["normal_arrival"] += 1
        if int(r.get("commands_constrained", 0)) > 0:
            counts["command_constrained"] += 1
        if r.get("collector_cutoff"):
            counts["collector_cutoff"] += 1
    n = max(1, counts["total"])
    out = {f"n_{k}": float(counts[k]) for k in CLOSED_LOOP_KEYS}
    out["success_ratio"] = counts["merged"] / n
    out["collision_ratio"] = counts["collision"] / n
    out["tailgate_ratio"] = counts["tailgate"] / n
    out["timeout_ratio"] = counts["timeout"] / n
    out["abnormal_removal_ratio"] = counts["abnormal_removal"] / n
    out["command_constrained_ratio"] = counts["command_constrained"] / n
    out["collector_cutoff_ratio"] = counts["collector_cutoff"] / n
    return out


# --------------------------------------------------------------------------- #
# 探针曲线与 AULC —— 已统一到 src.statistics（唯一实现）
# --------------------------------------------------------------------------- #
# 冻结前这里曾有一份独立的 AULC/ΔP/bootstrap 实现，与 src/statistics.py 并存，
# 靠 tests/test_statistics_crosscheck.py 锁在一起。两套实现意味着"统计版本"可以在看到
# 正式结果之后再挑，这是协议禁止的。现在只有 src.statistics.py 一份实现；下面保留的
# 名字是对它的**兼容转发**（deprecated），不再包含任何数学逻辑。
#
# 行为上的唯一差别：旧副本对非单调的 update 网格会静默排序，因此会接受一条错位的曲线；
# 规范实现要求严格递增并直接报错。所有调用点都使用协议固定的网格 (0,50,100,250,500)，
# 因此该差别不会改变任何既有结果，只会让错误的输入不再静默通过。
from . import statistics as _stats  # noqa: E402
from .statistics import (  # noqa: E402,F401
    PROBE_AGES_DEFAULT as PROBE_AGES,
    PROBE_UPDATES_DEFAULT as PROBE_UPDATE_POINTS,
    PROBE_U,
    RESAMPLES_DEFAULT as BOOTSTRAP_RESAMPLES,
    RNG_DEFAULT as BOOTSTRAP_RNG,
    PairingError,
    age_difference,
    aulc_from_errors,
    bootstrap_seed_bundles,
    curve_summary,
    delta_p as delta_P,
    probe_aulc,
    trapezoid_aulc,
)

DEPRECATION_NOTE = (
    "the second AULC/bootstrap implementation that used to live in src/evaluate.py has "
    "been removed; src/statistics.py is the single canonical implementation and these "
    "names are compatibility re-exports"
)


# --------------------------------------------------------------------------- #
# 配对聚合（只做行 -> ID 表的整形，数学在 src.statistics）
# --------------------------------------------------------------------------- #
PAIR_KEYS: Tuple[str, ...] = ("seed", "order", "probe", "method", "age")


def _pair_sort_key(row: dict) -> tuple:
    return tuple(str(row.get(k)) for k in PAIR_KEYS)


def paired_rows(rows: Sequence[dict], value_key: str = "aulc") -> List[dict]:
    """按 ID 排序后的配对行（输入顺序不影响结果）。"""
    return sorted(rows, key=_pair_sort_key)


def paired_age_difference(rows: Sequence[dict], method: str, age: int = 20,
                          baseline_age: int = 0, value_key: str = "aulc"
                          ) -> Dict[Tuple[int, str, str], float]:
    """按 (seed, order, probe) 配对计算 D_m = C_{m,age} - C_{m,0}。缺失配对显式报错。"""
    table: Dict[Tuple[int, str, str], Dict[int, float]] = {}
    for r in paired_rows(rows, value_key):
        if r.get("method") != method:
            continue
        k = (int(r["seed"]), str(r["order"]), str(r["probe"]))
        table.setdefault(k, {})[int(r["age"])] = float(r[value_key])
    if not table:
        raise PairingError(f"no rows for method {method!r}")
    out: Dict[Tuple[int, str, str], float] = {}
    for k, v in sorted(table.items()):
        if age not in v or baseline_age not in v:
            raise PairingError(
                f"配对缺失：{k} 需要 age={age} 与 age={baseline_age}，实际 {sorted(v)}")
        out[k] = age_difference(v[age], v[baseline_age])
    return out


def delta_P_by_pair(rows: Sequence[dict], method_a: str = "Reservoir",
                    method_b: str = "ReservoirCBPInspired", age: int = 20,
                    baseline_age: int = 0, value_key: str = "aulc"
                    ) -> Dict[Tuple[int, str, str], float]:
    """ΔP = D_A - D_B，按 (seed, order, probe) 配对；缺失配对报错，不填零。"""
    da = paired_age_difference(rows, method_a, age, baseline_age, value_key)
    db = paired_age_difference(rows, method_b, age, baseline_age, value_key)
    if set(da) != set(db):
        missing = set(da) ^ set(db)
        raise PairingError(f"ΔP 配对不齐：{sorted(missing)}")
    return {k: delta_P(da[k], db[k]) for k in sorted(da)}


def bundle_delta_P(rows: Sequence[dict], method_a: str = "Reservoir",
                   method_b: str = "ReservoirCBPInspired"
                   ) -> Dict[int, Dict[str, float]]:
    """把 ΔP 按 seed bundle 聚合成"每 bundle 一个数"（order 与 probe 在 seed 内等权）。"""
    per_pair = delta_P_by_pair(rows, method_a, method_b)
    out: Dict[int, Dict[str, float]] = {}
    for (seed, order, probe), v in sorted(per_pair.items()):
        out.setdefault(seed, {})[f"{order}|{probe}"] = float(v)
    return {s: {"delta_P": float(np.mean(list(d.values()))), "per_order_probe": d}
            for s, d in out.items()}


def paired_seed_bundle_bootstrap(
    by_seed: Dict[int, Dict[str, float]],
    resamples: int = BOOTSTRAP_RESAMPLES,
    rng: int = BOOTSTRAP_RNG,
) -> Dict[str, float]:
    """整 seed bundle 重采（协议 §11.2）——转发到唯一实现。

    `by_seed[seed]` 可以是该 seed bundle 内已经按 order/probe/age 等权聚合好的**单个数值**
    （例如该 bundle 的 ΔP），也可以是 `{order|probe: 值}` 的明细；后者在 bundle 内再等权一次。
    """
    flat: Dict[int, float] = {}
    for seed, value in by_seed.items():
        if isinstance(value, Mapping):
            flat[int(seed)] = float(np.mean([float(v) for v in value.values()]))
        else:
            flat[int(seed)] = float(value)
    return _stats.bootstrap_seed_bundles(flat, resamples=resamples, rng_seed=rng)


# --------------------------------------------------------------------------- #
# 固定预测面板
# --------------------------------------------------------------------------- #
@dataclass
class PredictionOrigin:
    regime: str
    episode_id: int
    episode_seed: int
    origin_step: int
    obs_hist: np.ndarray          # (history+1, 8)
    act_hist: np.ndarray          # (history, 1)
    future_actions: np.ndarray    # (H, 1) 固定动作序列
    true_future: np.ndarray       # (H, 1) 真实未来 gap 序列
    n_future_valid: int
    eval_id: int


def build_prediction_panel(env_factory, regimes: Sequence[str], n_episodes_per_regime: int,
                           seed: int, stride: int = 15, history_states: int = HISTORY_STEPS,
                           horizon: int = 15, action: float = 0.5
                           ) -> List[PredictionOrigin]:
    """为每个机制生成独立的固定预测 episode 与 origin（stride=15，与参考一致）。

    预测面板的固定动作序列 = 常数 `action`（可审计、与候选规划共用 rollout API）。
    不足历史/未来的 origin 直接跳过，不按方法筛样。
    """
    rng = np.random.default_rng(int(seed))
    panel: List[PredictionOrigin] = []
    eval_id = 0
    for regime in regimes:
        env = env_factory(regime)
        for ep in range(int(n_episodes_per_regime)):
            init = InitCondition.sample(rng)
            obs = np.asarray(env.reset(regime, init), dtype=np.float64)
            traj = [obs.copy()]
            actions: List[float] = []
            done = False
            while not done and len(actions) < 150:
                o, d, info = env.step(float(action))
                actions.append(float(action))
                traj.append(np.asarray(o, dtype=np.float64).copy())
                done = bool(d)
            arr = np.asarray(traj, dtype=np.float64)          # (L+1, 8)
            L = len(actions)
            t = stride
            while t + horizon <= L:
                hist = arr[t - history_states: t + 1]
                if hist.shape[0] == history_states + 1:
                    panel.append(PredictionOrigin(
                        regime=regime, episode_id=ep, episode_seed=int(init.seed),
                        origin_step=t,
                        obs_hist=hist.astype(np.float32),
                        act_hist=np.asarray(actions[t - history_states:t],
                                            dtype=np.float32)[:, None],
                        future_actions=np.full((horizon, 1), float(action), dtype=np.float32),
                        true_future=arr[t: t + horizon + 1].astype(np.float32),
                        n_future_valid=horizon, eval_id=eval_id))
                    eval_id += 1
                t += stride
        env.close()
    return panel


def panel_hash(panel: Sequence[PredictionOrigin], extra: Optional[dict] = None) -> str:
    h = hashlib.sha256()
    for o in panel:
        h.update(f"{o.regime}|{o.episode_id}|{o.episode_seed}|{o.origin_step}|{o.eval_id}"
                 .encode("ascii"))
        h.update(np.ascontiguousarray(o.obs_hist).tobytes())
        h.update(np.ascontiguousarray(o.future_actions).tobytes())
    if extra:
        h.update(json.dumps(extra, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def evaluate_prediction_panel(model, panel: Sequence[PredictionOrigin], n_particles: int = 8
                              ) -> Dict[str, object]:
    """在固定面板上评价 E_gap（origin→episode→regime 逐级等权）。"""
    errors, eps, regs = [], [], []
    for o in panel:
        out = model.rollout_from_history(o.obs_hist, o.act_hist, o.future_actions,
                                        n_particles=n_particles, eval_id=o.eval_id)
        mean_traj = np.asarray(out["mean_traj"])
        true_traj = np.concatenate([o.obs_hist[-1][None], o.true_future], axis=0)
        err = trajectory_gap_error(mean_traj, true_traj, o.n_future_valid)
        if np.isfinite(err["gap_mae"]):
            errors.append(err["gap_mae"])
            eps.append(o.episode_id)
            regs.append(o.regime)
    agg = e_gap(errors, eps, regs)
    agg["panel_size"] = len(panel)
    return agg


if __name__ == "__main__":  # pragma: no cover
    import json
    print(json.dumps({
        "probe_update_points": list(PROBE_UPDATE_POINTS),
        "probe_ages": list(PROBE_AGES),
        "hand_check_constant_curve_aulc": aulc_from_errors([2.0] * 5),
        "hand_check_linear_curve_aulc": aulc_from_errors(
            [2.0 + 0.002 * u for u in PROBE_UPDATE_POINTS]),
    }, indent=2))
