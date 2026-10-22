"""E4 CBP-inspired 局部单元维护（协议 §6.4 / 交接 §6.4）。

作用范围
--------
**只在速度预测器的单个前馈隐藏层**（`Linear → ReLU → Linear`，即 `model.speed_hidden`）。
不重置 GRU、latent 语义、decoder 输出坐标、共享运动学或规范化统计。

效用与替换
----------
    u_{i,t} = eta * u_{i,t-1} + (1 - eta) * mean_{valid,batch} |h_i| * mean_outputs |W_out[:, i]|
    U_{i,t} = u_{i,t} / (1 - eta^t)                     # 年龄 bias correction
    eligible_i  ⇔  age_i >= maturity_updates
    credit     += rho * eligible_count                  # 分数 credit，**不每步 floor 成 0**
    while credit >= 1: 选中最低 U 的成熟单元 → 替换 → credit -= 1

替换 = 入边依**初始同分布** `U(-1/√fan_in, 1/√fan_in)` 重初始化、bias=0、出边置零、age/utility 归零。

优化器语义（协议 §6.5）
----------------------
只把被选中单元对应的 AdamW `exp_avg/exp_avg_sq` 清零，**保留 tensor 级 `step`**；
这被称作"局部 moment reset"，**不**声称新单元获得了完整的 fresh-Adam bias correction。
未选中参数与其 moment 一律不动，绝不整层清零。

计数规则（交接 §6.4）
--------------------
只在**有效 optimizer update** 调用一次：梯度累积的 microstep 与 AMP 跳过的 step 都不调用，
因此不计入年龄、也不累积 credit。所有随机数来自本适配器**独立**的 generator，
绝不消耗采集/回放 RNG（协议 §6.2）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .rssm import linear_init_bound


@dataclass
class CBPConfig:
    eta: float = 0.99
    maturity_updates: int = 500
    rho: float = 1e-5
    layer_id: str = "speed_hidden"
    bias_correction: bool = True
    outgoing_init: str = "zero"
    fractional_credit: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ReplacementEvent:
    update_index: int
    unit_id: int
    age_at_replacement: int
    raw_utility: float
    corrected_utility: float
    replacement_credit_before: float
    incoming_hash_before: str
    incoming_hash_after: str
    outgoing_hash_before: str
    outgoing_hash_after: str
    moment_reset_scope: str = "selected_rows_and_cols_only_tensor_step_kept"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _tensor_hash(t: torch.Tensor) -> str:
    arr = t.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:32]


class CBPAdapter:
    """速度预测器隐藏层的局部低效用单元维护。"""

    def __init__(self, model: nn.Module, cfg: Optional[CBPConfig] = None, enabled: bool = True):
        self.cfg = cfg or CBPConfig()
        self.enabled = bool(enabled)
        self.hidden: nn.Linear = getattr(model, self.cfg.layer_id)
        if not isinstance(self.hidden, nn.Linear):
            raise TypeError(f"{self.cfg.layer_id} 必须是 nn.Linear")
        # 出边层：隐藏层之后紧跟的 Linear（ReLU 之后）
        self.out_layer: nn.Linear = self._find_outgoing_layer(model)
        if self.out_layer.weight.shape[1] != self.hidden.out_features:
            raise ValueError("出边层输入维度与隐藏层单元数不一致")

        n = int(self.hidden.out_features)
        self.n_units = n
        # The utility bookkeeping must live on the SAME device as the layer it tracks.
        # Built on CPU it works only while training is on CPU and fails on the first
        # update under CUDA with "Expected all tensors to be on the same device".
        # The device is read from the tracked weights, so no caller has to pass it.
        self.device = self.hidden.weight.device
        self._ema = torch.zeros(n, device=self.device)
        self.corrected_utility = torch.zeros(n, device=self.device)
        self.age = torch.zeros(n, dtype=torch.long, device=self.device)
        self.credit = 0.0
        self.update_index = 0
        self.replacements = 0
        self.events: List[ReplacementEvent] = []
        # 独立的维护 RNG：不消耗采集/回放/训练 RNG。必须与所跟踪的层同设备，
        # 否则 uniform_(generator=...) 在 CUDA 上会抛
        # "Expected a 'cuda' device type for generator but found 'cpu'"。
        self.rng_device = str(self.device)
        self.reset_rng = torch.Generator(device=self.rng_device)
        self.reset_rng.manual_seed(int(self.cfg.seed) ^ 0x5EED)
        self._init_bound = linear_init_bound(self.hidden)

    @staticmethod
    def _find_outgoing_layer(model: nn.Module) -> nn.Linear:
        """速度预测器结构固定为 Linear → ReLU → Linear；取第二个 Linear。"""
        linears = [m for m in model.speed_out.modules() if isinstance(m, nn.Linear)]
        if linears:
            return linears[0]
        raise AttributeError("找不到速度预测器输出层")

    # ------------------------------------------------------------------ #
    def layer_parameter_names(self, model: nn.Module) -> Tuple[str, str]:
        names = {id(m): n for n, m in model.named_modules()}
        return names[id(self.hidden)], names[id(self.out_layer)]

    def on_valid_update(self, model: nn.Module, activation: Optional[torch.Tensor],
                        valid_mask: Optional[torch.Tensor], optimizer: torch.optim.Optimizer,
                        update_index: Optional[int] = None) -> Optional[ReplacementEvent]:
        """一次**有效** optimizer update 后调用（microstep/AMP skip 不调用）。"""
        if not self.enabled:
            return None
        if update_index is None:
            self.update_index += 1
        else:
            self.update_index = int(update_index)
        t = self.update_index
        self.age += 1

        if activation is not None:
            act = activation.detach()
            if act.dim() != 3:
                raise ValueError("activation 必须是 (B, T, units)")
            if valid_mask is None:
                valid_mask = torch.ones(act.shape[:2], dtype=torch.bool, device=act.device)
            m = valid_mask.detach().to(act.dtype)
            denom = m.sum().clamp_min(1.0)
            mean_abs_act = (act.abs() * m[:, :, None]).sum(dim=(0, 1)) / denom
        else:
            mean_abs_act = torch.zeros(self.n_units, dtype=self._ema.dtype, device=self.device)

        w_out = self.out_layer.weight.detach()
        mean_abs_out = w_out.abs().mean(dim=0).to(self._ema.dtype)
        u = mean_abs_act.to(self._ema.dtype) * mean_abs_out

        self._ema = self.cfg.eta * self._ema + (1.0 - self.cfg.eta) * u
        if self.cfg.bias_correction:
            denom = 1.0 - self.cfg.eta ** t
            self.corrected_utility = self._ema / max(denom, 1e-12)
        else:
            self.corrected_utility = self._ema.clone()

        eligible = self.age >= int(self.cfg.maturity_updates)
        n_eligible = int(eligible.sum().item())
        self.credit += float(self.cfg.rho) * n_eligible     # 分数 credit 会累积，不 floor

        event: Optional[ReplacementEvent] = None
        while self.credit >= 1.0 and n_eligible > 0:
            event = self._replace_lowest(model, eligible, optimizer)
            self.credit -= 1.0
            eligible = self.age >= int(self.cfg.maturity_updates)
            n_eligible = int(eligible.sum().item())
        return event

    # ------------------------------------------------------------------ #
    def _replace_lowest(self, model: nn.Module, eligible: torch.Tensor,
                        optimizer: torch.optim.Optimizer) -> ReplacementEvent:
        util = self.corrected_utility.clone()
        util[~eligible] = float("inf")
        unit = int(torch.argmin(util).item())
        age_at = int(self.age[unit].item())
        raw = float(self._ema[unit].item())
        corrected = float(self.corrected_utility[unit].item())
        credit_before = float(self.credit)

        w_in_before = _tensor_hash(self.hidden.weight[unit])
        w_out_before = _tensor_hash(self.out_layer.weight[:, unit])

        with torch.no_grad():
            # 入边：依初始同分布重初始化；bias = 0
            self.hidden.weight[unit].uniform_(-self._init_bound, self._init_bound,
                                              generator=self.reset_rng)
            if self.hidden.bias is not None:
                self.hidden.bias[unit] = 0.0
            # 出边：置零
            self.out_layer.weight[:, unit] = 0.0
        self._reset_selected_moments(optimizer, unit)

        self.age[unit] = 0
        self._ema[unit] = 0.0
        self.corrected_utility[unit] = 0.0
        self.replacements += 1

        ev = ReplacementEvent(
            update_index=self.update_index, unit_id=unit, age_at_replacement=age_at,
            raw_utility=raw, corrected_utility=corrected,
            replacement_credit_before=credit_before,
            incoming_hash_before=w_in_before, incoming_hash_after=_tensor_hash(self.hidden.weight[unit]),
            outgoing_hash_before=w_out_before, outgoing_hash_after=_tensor_hash(self.out_layer.weight[:, unit]),
        )
        self.events.append(ev)
        return ev

    def _reset_selected_moments(self, optimizer: torch.optim.Optimizer, unit: int) -> None:
        """局部 moment 重置：只清被选单元的 exp_avg/exp_avg_sq，保留 tensor step。"""
        state = getattr(optimizer, "state", {})
        for p, grad_slice in ((self.hidden.weight, ("row", unit)),
                              (self.hidden.bias, ("row", unit)),
                              (self.out_layer.weight, ("col", unit))):
            if p is None:
                continue
            st = state.get(p, None)
            if not st:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in st:
                    continue
                with torch.no_grad():
                    if grad_slice[0] == "row":
                        st[key][unit].zero_()
                    else:
                        st[key][:, unit].zero_()
            # 明确不清 st["step"]

    # ------------------------------------------------------------------ #
    def checkpoint(self) -> dict:
        return {
            "config": self.cfg.to_dict(), "enabled": self.enabled, "n_units": self.n_units,
            "ema": self._ema.tolist(), "corrected_utility": self.corrected_utility.tolist(),
            "age": self.age.tolist(), "credit": self.credit, "update_index": self.update_index,
            "replacements": self.replacements,
            "events": [e.to_dict() for e in self.events],
            # The reset generator's state SIZE depends on its device (5056 bytes on CPU,
            # 16 on CUDA), so the checkpoint has to record the device as well as the bytes.
            "reset_rng_device": str(self.device) if isinstance(self.device, str)
            else str(self.device),
            "reset_rng_state": self.reset_rng.get_state().tolist(),
        }

    def restore_checkpoint(self, state: Mapping[str, Any]) -> None:
        """Restore this adapter from :meth:`checkpoint`, completely.

        Restoring the counters without the **replacement event history** leaves a
        restored adapter whose ``replacements`` count matches but whose audit trail
        is empty.  That is not a cosmetic gap: ``MethodRunner.state_hash()`` hashes
        the adapter checkpoint, so a partially restored adapter reported a
        different state hash from its own checkpoint and the development chain's
        restore check failed for the CBP arm alone.

        The reset generator is rebuilt on the **recorded** device.  A CUDA
        generator's state is 16 bytes and a CPU generator's is 5056, so a state
        restored onto the wrong device raises
        ``Expected either a CPUGeneratorImplStateLegacy of size 5048 or a
        CPUGeneratorImplState of size 5056 but found the input RNG state size to
        be 16``.
        """
        import torch as _torch

        for key, value in state.get("config", {}).items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)
        self.enabled = bool(state.get("enabled", self.enabled))
        self._ema = _torch.tensor(state["ema"], dtype=self._ema.dtype, device=self.device)
        self.corrected_utility = _torch.tensor(
            state["corrected_utility"], dtype=self.corrected_utility.dtype, device=self.device)
        self.age = _torch.tensor(state["age"], dtype=self.age.dtype, device=self.device)
        self.credit = float(state["credit"])
        self.update_index = int(state["update_index"])
        self.replacements = int(state["replacements"])
        self.events = [ReplacementEvent(**{k: v for k, v in ev.items()
                                           if k in ReplacementEvent.__dataclass_fields__})
                       for ev in state.get("events", [])]
        payload = [int(x) for x in state["reset_rng_state"]]
        device = state.get("reset_rng_device")
        if device is None:
            # legacy checkpoint without a recorded device: the state length identifies it
            device = "cuda" if len(payload) <= 64 else "cpu"
        self.rng_device = str(device)
        self.reset_rng = _torch.Generator(device=self.rng_device)
        self.reset_rng.set_state(_torch.tensor(payload, dtype=_torch.uint8, device="cpu"))

    def restore_rng_state(self, state: Sequence[int], device: Optional[str] = None) -> None:
        """Restore ``reset_rng``, rebuilding the generator on the right device.

        ``set_state`` requires a CPU ``uint8`` tensor even for a CUDA generator, but
        the *size* it accepts depends on the generator's device, so the generator
        itself has to be recreated when the recorded device differs from the
        current one.
        """
        import torch as _torch

        payload = [int(x) for x in state]
        target = str(device or getattr(self, "rng_device", "cpu"))
        if str(getattr(self, "rng_device", "")) != target:
            self.rng_device = target
            self.reset_rng = _torch.Generator(device=target)
        self.reset_rng.set_state(
            _torch.tensor(payload, dtype=_torch.uint8, device="cpu"))

    def audit(self) -> dict:
        elig = self.age >= int(self.cfg.maturity_updates)
        return {
            "enabled": self.enabled, "n_units": self.n_units,
            "update_index": self.update_index, "replacements": self.replacements,
            "credit": self.credit, "mature_units": int(elig.sum().item()),
            "min_corrected_utility": float(self.corrected_utility.min().item()),
            "max_corrected_utility": float(self.corrected_utility.max().item()),
            "mean_age": float(self.age.float().mean().item()),
            "last_events": [e.to_dict() for e in self.events[-5:]],
        }


def make_cbp(model: nn.Module, enabled: bool = True, eta: float = 0.99,
             maturity_updates: int = 500, rho: float = 1e-5, seed: int = 0) -> CBPAdapter:
    cfg = CBPConfig(eta=eta, maturity_updates=maturity_updates, rho=rho, seed=seed)
    return CBPAdapter(model, cfg, enabled=enabled)
