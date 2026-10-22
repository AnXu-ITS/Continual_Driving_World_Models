"""E4 继续学习能力探针（协议 §9；交接 §6.5）。

三种探针
--------
1. **P-standard（主探针）**：对每个方法在 k=0/4/8/12/20 的检查点副本执行
   （1）复制网络权重与**固定规范化**，**不复制主 buffer**；
   （2）创建**相同 fresh optimizer**（常数 lr，不承接 age-dependent schedule）；
   （3）禁用主方法特有的回放、双记忆与 CBP；
   （4）所有年龄获得**相同 probe_adapt 数据顺序**、batch=32、同样 500 updates；
   （5）在 u=0/50/100/250/500 用冻结副本在 probe_eval 上评 E_gap；
   （6）主模型 / optimizer / buffer / 全部 RNG 的 hash 在前后必须完全一致。
2. **P-carryopt（次要）**：复制主 optimizer 的 moment/step，lr 设为与标准探针相同的常数，
   仍不用主 replay、不执行 CBP。来源完整可追溯（`optimizer_origin`）。
3. **fresh-weight 参考**：同架构随机初始化模型在相同 P 数据与 U 下的曲线；
   明确缺少 A 预训练经验，**不是**严格等能力上界。每 seed/probe 只训练一次，跨年龄复用。

主量（协议 §9.5）
----------------
    C = (1/U) ∫ E du（预定点梯形）  D_m = C_{m,20} - C_{m,0}  ΔP = D_R - D_C
同时报告 E(0)、E(U)、绝对改善；AULC 高不自动等于学习速率低。
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .cbp_adapter import CBPAdapter  # noqa: F401  (文档/类型自检用)
from .evaluate import (PROBE_AGES, PROBE_U, PROBE_UPDATE_POINTS, age_difference, aulc_from_errors,
                       curve_summary, delta_P, evaluate_prediction_panel)
from .replay import Segment, segments_to_batch
from .rssm import E4RSSM, ModelConfig, build_model
from .train import _state_to_device

PROBE_MODES: Tuple[str, ...] = ("standard", "carryopt", "fresh_weight")

# 探针优化器与主优化器使用同一常数 lr / weight_decay / clip（协议 §6.5 的统一 AdamW 基线）
PROBE_LR: float = 3e-4
PROBE_WEIGHT_DECAY: float = 1e-4
PROBE_GRAD_CLIP: float = 10.0


@dataclass
class ProbeSpec:
    probe_id: str = "P1"
    ages: Sequence[int] = PROBE_AGES
    update_points: Sequence[int] = PROBE_UPDATE_POINTS
    U: int = PROBE_U
    batch_segments: int = 32
    lr: float = PROBE_LR
    weight_decay: float = PROBE_WEIGHT_DECAY
    grad_clip: float = PROBE_GRAD_CLIP
    seed: int = 0
    n_particles: int = 8

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["ages"] = list(self.ages)
        d["update_points"] = list(self.update_points)
        return d


@dataclass
class ProbeRecord:
    main_checkpoint_hash: str
    age: int
    probe_id: str
    probe_mode: str
    adapt_data_hash: str
    eval_data_hash: str
    optimizer_origin: str
    update_index: int
    E_gap: float
    start_error: float
    end_error: float
    main_state_hash_before: str
    main_state_hash_after: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _hash_segments(segs: Sequence[Segment]) -> str:
    h = hashlib.sha256()
    for s in segs:
        h.update(s.content_key().encode("ascii"))
    return h.hexdigest()


def _hash_panel(panel: Sequence) -> str:
    h = hashlib.sha256()
    for o in panel:
        h.update(f"{getattr(o, 'regime', '')}|{getattr(o, 'eval_id', '')}".encode("ascii"))
        h.update(np.ascontiguousarray(o.obs_hist).tobytes())
    return h.hexdigest()


def make_batch_index(n_available: int, n_updates: int, batch_segments: int,
                     seed: int) -> np.ndarray:
    """预先生成所有年龄共用的 minibatch 索引（相同数据顺序，含重复采样）。"""
    g = np.random.default_rng(int(seed))
    if n_available <= 0:
        raise ValueError("probe_adapt 为空")
    return g.integers(0, int(n_available), size=(int(n_updates), int(batch_segments)))


class ProbeRunner:
    """在**与主学习器隔离的副本**上执行探针适应与评分。"""

    def __init__(self, spec: Optional[ProbeSpec] = None,
                 eval_fn: Optional[Callable[[E4RSSM], float]] = None,
                 device: str | torch.device = "cpu"):
        self.spec = spec or ProbeSpec()
        self.eval_fn = eval_fn
        self.device = torch.device(device)

    # ------------------------------------------------------------------ #
    def _score(self, model: E4RSSM, panel: Optional[Sequence]) -> float:
        if self.eval_fn is not None:
            return float(self.eval_fn(model))
        if panel is None:
            raise ValueError("未提供 eval_fn 时必须给出 probe_eval 面板")
        return float(evaluate_prediction_panel(model, panel, self.spec.n_particles)["E_gap"])

    def _fit(self, model: E4RSSM, adapt: Sequence[Segment], index: np.ndarray,
             optimizer: torch.optim.Optimizer, stop_at: int,
             start_at: int = 0) -> Dict[str, float]:
        """只训练到第 stop_at 次 update（从 start_at 继续，便于在多个 u 点评分）。"""
        # The reparameterisation draws must come from a generator on the SAME device
        # as the tensor: a CPU generator paired with CUDA weights raises
        # "Expected a 'cuda' device type for generator but found 'cpu'".
        # This is the same defect class as the training-side fix in
        # ``MethodRunner.train_rng``; the seed and therefore the draw sequence are
        # unchanged, only the device the generator lives on.
        gen = torch.Generator(device=self.device).manual_seed(int(self.spec.seed) + 977)
        model.train(True)
        terms: Dict[str, float] = {}
        losses: List[float] = []
        for u in range(int(start_at), int(stop_at)):
            idx = index[u]
            segs = [adapt[int(i)] for i in idx]
            batch_np = segments_to_batch(segs)
            batch = {k: torch.as_tensor(v, device=self.device) for k, v in batch_np.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model.loss(batch, generator=gen)
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.spec.grad_clip)
            optimizer.step()
            losses.append(float(out["total"].detach().cpu()))
            terms = {k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                     for k, v in out.items()}
        terms["mean_total_over_window"] = float(np.mean(losses)) if losses else float("nan")
        return terms

    # ------------------------------------------------------------------ #
    def run_standard(self, *, main_state_dict: dict, adapt: Sequence[Segment],
                     panel: Optional[Sequence] = None,
                     main_state_hash_fn: Callable[[], str],
                     main_checkpoint_hash: str = "", age: int = 0,
                     probe_id: Optional[str] = None) -> List[ProbeRecord]:
        """标准探针：主状态 hash 前后必须一致，任何变化直接报错（fail loud）。"""
        probe_id = probe_id or self.spec.probe_id
        h_before = main_state_hash_fn()
        index = make_batch_index(len(adapt), max(self.spec.update_points), self.spec.batch_segments,
                                 self.spec.seed)
        adapt_h, eval_h = _hash_segments(adapt), (_hash_panel(panel) if panel else "no-panel")

        model = build_model(ModelConfig(**self._arch_kwargs(main_state_dict)), None)
        model = model.to(self.device)
        model.load_state_dict(_state_to_device(main_state_dict, self.device))
        for p in model.parameters():
            p.requires_grad_(True)
        # fresh optimizer：常数 lr，不承接主 schedule / moment / step
        opt = torch.optim.AdamW(model.parameters(), lr=float(self.spec.lr),
                                weight_decay=float(self.spec.weight_decay))

        records: List[ProbeRecord] = []
        points = sorted(int(u) for u in self.spec.update_points)
        for u in points:
            if u > 0:
                self._fit(model, adapt, index, opt, stop_at=u, start_at=self._prev_point(points, u))
            e = self._score(model, panel)
            records.append(ProbeRecord(
                main_checkpoint_hash=main_checkpoint_hash, age=int(age), probe_id=probe_id,
                probe_mode="standard", adapt_data_hash=adapt_h, eval_data_hash=eval_h,
                optimizer_origin="fresh_adamw_constant_lr", update_index=int(u), E_gap=float(e),
                start_error=float(records[0].E_gap) if records else float(e),
                end_error=float(e), main_state_hash_before=h_before, main_state_hash_after=""))
        h_after = main_state_hash_fn()
        if h_after != h_before:
            raise AssertionError(
                "标准探针污染了主 learner 状态：hash 前后不一致\n"
                f"before={h_before}\nafter ={h_after}")
        for r in records:
            r.main_state_hash_after = h_after
        return records

    @staticmethod
    def _prev_point(points: Sequence[int], u: int) -> int:
        prev = 0
        for p in points:
            if p >= u:
                break
            prev = p
        return prev

    @staticmethod
    def _arch_kwargs(state_dict: dict) -> dict:
        """从 state_dict 复原架构参数（不依赖调用方传 config）。"""
        latent = int(state_dict["gru.weight_ih"].shape[1]) - 1     # latent + act_dim
        deter = int(state_dict["gru.weight_hh"].shape[1])
        enc = int(state_dict["encoder.0.weight"].shape[0])
        prior_hidden = int(state_dict["prior_net.0.weight"].shape[0])
        pred_hidden = int(state_dict["speed_hidden.weight"].shape[0])
        obs_dim = int(state_dict["encoder.0.weight"].shape[1])
        return {"obs_dim": obs_dim, "act_dim": 1, "deter": deter, "latent": latent,
                "enc_width": enc, "prior_hidden": prior_hidden, "pred_hidden": pred_hidden}

    # ------------------------------------------------------------------ #
    def run_carryopt(self, *, main_state_dict: dict, main_optimizer_state: dict,
                     adapt: Sequence[Segment], panel: Optional[Sequence] = None,
                     main_state_hash_fn: Callable[[], str],
                     main_checkpoint_hash: str = "", age: int = 0,
                     probe_id: Optional[str] = None) -> List[ProbeRecord]:
        """P-carryopt：复制主 optimizer 的 moment/step，lr 置为相同常数。"""
        probe_id = probe_id or self.spec.probe_id
        h_before = main_state_hash_fn()
        index = make_batch_index(len(adapt), max(self.spec.update_points), self.spec.batch_segments,
                                 self.spec.seed)
        adapt_h, eval_h = _hash_segments(adapt), (_hash_panel(panel) if panel else "no-panel")

        model = build_model(ModelConfig(**self._arch_kwargs(main_state_dict)), None)
        model = model.to(self.device)
        model.load_state_dict(_state_to_device(main_state_dict, self.device))
        opt = torch.optim.AdamW(model.parameters(), lr=float(self.spec.lr),
                                weight_decay=float(self.spec.weight_decay))
        # 追溯复制：按参数顺序映射 moment/step，并覆盖 lr 为常数
        src = main_optimizer_state
        src_state = src.get("state", {})
        for new_idx, p in enumerate(model.parameters()):
            if new_idx in src_state:
                st = src_state[new_idx]
                opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v))
                                for k, v in st.items()}
        for g in opt.param_groups:
            g["lr"] = float(self.spec.lr)

        records: List[ProbeRecord] = []
        points = sorted(int(u) for u in self.spec.update_points)
        for u in points:
            if u > 0:
                self._fit(model, adapt, index, opt, stop_at=u, start_at=self._prev_point(points, u))
            e = self._score(model, panel)
            records.append(ProbeRecord(
                main_checkpoint_hash=main_checkpoint_hash, age=int(age), probe_id=probe_id,
                probe_mode="carryopt", adapt_data_hash=adapt_h, eval_data_hash=eval_h,
                optimizer_origin=f"carried_adamw_moments_from_main(param_count={len(src_state)})",
                update_index=int(u), E_gap=float(e),
                start_error=float(records[0].E_gap) if records else float(e), end_error=float(e),
                main_state_hash_before=h_before, main_state_hash_after=""))
        h_after = main_state_hash_fn()
        if h_after != h_before:
            raise AssertionError("carryopt 探针污染了主 learner 状态")
        for r in records:
            r.main_state_hash_after = h_after
        return records

    # ------------------------------------------------------------------ #
    def run_fresh_weight(self, *, arch_state_dict: dict, adapt: Sequence[Segment],
                         panel: Optional[Sequence] = None,
                         probe_id: Optional[str] = None, age_tag: str = "fresh",
                         ) -> List[ProbeRecord]:
        """fresh-weight 参考：同架构随机初始化；每 seed/probe 只训练一次，跨年龄复用。"""
        probe_id = probe_id or self.spec.probe_id
        index = make_batch_index(len(adapt), max(self.spec.update_points), self.spec.batch_segments,
                                 self.spec.seed)
        adapt_h, eval_h = _hash_segments(adapt), (_hash_panel(panel) if panel else "no-panel")
        model = build_model(ModelConfig(**self._arch_kwargs(arch_state_dict)), None,
                            seed=int(self.spec.seed))
        model = model.to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(self.spec.lr),
                                weight_decay=float(self.spec.weight_decay))
        records: List[ProbeRecord] = []
        points = sorted(int(u) for u in self.spec.update_points)
        for u in points:
            if u > 0:
                self._fit(model, adapt, index, opt, stop_at=u,
                          start_at=self._prev_point(points, u))
            e = self._score(model, panel)
            records.append(ProbeRecord(
                main_checkpoint_hash="", age=int(self.spec.ages[-1]) if self.spec.ages else 0,
                probe_id=probe_id, probe_mode="fresh_weight", adapt_data_hash=adapt_h,
                eval_data_hash=eval_h,
                optimizer_origin="fresh_random_init_no_A_pretrain", update_index=int(u),
                E_gap=float(e),
                start_error=float(records[0].E_gap) if records else float(e), end_error=float(e),
                main_state_hash_before="", main_state_hash_after=""))
        return records


# --------------------------------------------------------------------------- #
# 曲线与主量
# --------------------------------------------------------------------------- #
def curve_from_records(records: Sequence[ProbeRecord],
                       update_points: Sequence[int] = PROBE_UPDATE_POINTS,
                       U: int = PROBE_U) -> Dict[str, float]:
    pts = {int(r.update_index): float(r.E_gap) for r in records}
    missing = [int(u) for u in update_points if int(u) not in pts]
    if missing:
        raise KeyError(f"探针曲线缺少评分点 {missing}")
    errors = [pts[int(u)] for u in update_points]
    return curve_summary(errors, update_points, U)


def aulc_rows(entries: Sequence[Tuple[dict, Sequence[ProbeRecord]]],
              update_points: Sequence[int] = PROBE_UPDATE_POINTS, U: int = PROBE_U) -> List[dict]:
    """把 (外层配对键, 该键下的探针记录) 转成带 aulc/E(0)/E(U) 的扁平行。"""
    rows: List[dict] = []
    for key, recs in entries:
        s = curve_from_records(recs, update_points, U)
        row = dict(key)
        row.update(s)
        row["n_points"] = int(len(update_points))
        rows.append(row)
    return rows


def age_differences(rows: Sequence[dict], age: int = 20, baseline_age: int = 0
                    ) -> Dict[Tuple, float]:
    """D = C_{age} - C_{baseline}，按 (seed, order, probe, method) 配对。"""
    table: Dict[Tuple, Dict[int, float]] = {}
    for r in rows:
        k = (r["seed"], r["order"], r["probe"], r["method"])
        table.setdefault(k, {})[int(r["age"])] = float(r["aulc"])
    out: Dict[Tuple, float] = {}
    for k, v in sorted(table.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if age not in v or baseline_age not in v:
            raise KeyError(f"配对缺失 {k}: 需要 age={age} 与 {baseline_age}，实际 {sorted(v)}")
        out[k] = age_difference(v[age], v[baseline_age])
    return out


def delta_P_rows(rows: Sequence[dict], method_a: str = "Reservoir",
                 method_b: str = "ReservoirCBPInspired", age: int = 20,
                 baseline_age: int = 0) -> Dict[Tuple, float]:
    """ΔP = D_A - D_B（正值表示 CBP 适配版更好地限制了有限预算学习负担的增长）。

    `age`/`baseline_age` 默认 20/0（正式设置）；开发规模可传实际可用的最大年龄与 0。
    """
    da_all = age_differences(rows, age, baseline_age)
    ka = {k: v for k, v in da_all.items() if k[3] == method_a}
    kb = {k: v for k, v in da_all.items() if k[3] == method_b}
    key_a = {(k[0], k[1], k[2]): v for k, v in ka.items()}
    key_b = {(k[0], k[1], k[2]): v for k, v in kb.items()}
    if set(key_a) != set(key_b):
        raise KeyError(f"ΔP 配对不齐：{sorted(set(key_a) ^ set(key_b))}")
    return {k: delta_P(key_a[k], key_b[k]) for k in sorted(key_a, key=lambda t: tuple(map(str, t)))}


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps({"probe_modes": list(PROBE_MODES), "ages": list(PROBE_AGES),
                      "update_points": list(PROBE_UPDATE_POINTS)}, indent=2))
