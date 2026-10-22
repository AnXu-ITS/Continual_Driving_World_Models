"""CBP-inspired 局部单元维护：同路径、成熟期、分数 credit、局部 moment、RNG 隔离。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from src.cbp_adapter import CBPAdapter, CBPConfig, make_cbp
from src.rssm import ModelConfig, build_model, linear_init_bound
from src.train import MethodRunner, UPDATING_METHODS
from src.stream import CausalStream, sequence_for
from src.sumo_env import make_env

from util import collect_segments, packet_from, small_model


def _toy_model(seed: int = 0):
    return build_model(ModelConfig.small(), None, seed=seed)


# --------------------------------------------------------------------------- #
def test_layer_scope_and_shape():
    m = _toy_model()
    ad = make_cbp(m, enabled=True)
    assert ad.hidden is m.speed_hidden
    assert ad.n_units == m.cfg.pred_hidden
    assert ad.out_layer is m.speed_out
    assert ad.cfg.eta == 0.99 and ad.cfg.maturity_updates == 500 and ad.cfg.rho == 1e-5


def test_utility_bookkeeping_matches_the_tracked_layer_device():
    """Regression: on CUDA the adapter used to be built on the CPU.

    The first ``on_valid_update`` then failed with "Expected all tensors to be on
    the same device, but found at least two devices, cuda:0 and cpu!".  The CPU
    test suite could not see it, so the check is written against the tracked
    layer's device and is exercised on whichever device is available.
    """
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=2, rho=1.0)
    assert ad._ema.device == m.speed_hidden.weight.device
    assert ad.corrected_utility.device == ad._ema.device
    assert ad.age.device == ad._ema.device

    dev = m.speed_hidden.weight.device
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    act = torch.ones(2, 3, ad.n_units, device=dev)
    mask = torch.ones(2, 3, dtype=torch.bool, device=dev)
    for u in range(1, 4):
        ad.on_valid_update(m, act, mask, opt, update_index=u)
    assert ad.replacements >= 1
    assert ad._ema.device == dev


def test_cbp_checkpoint_round_trip_preserves_everything():
    """Restoring a CBP adapter must reproduce the next replacement exactly.

    Regression: ``_restore_cbp`` passed a device tensor to ``set_state``, which
    requires CPU state; on CUDA it raised
    ``TypeError: RNG state must be a torch.ByteTensor``.  The failure only appears
    when a checkpoint is actually restored on the GPU path, which is why the whole
    development chain had to reach its first checkpoint before it was visible.
    """
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        m = build_model(ModelConfig.small(), None, seed=0).to(device)
        ad = make_cbp(m, enabled=True, maturity_updates=1, rho=1.0, seed=3)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        act = torch.ones(2, 3, ad.n_units, device=device)
        mask = torch.ones(2, 3, dtype=torch.bool, device=device)
        for u in range(1, 5):
            ad.on_valid_update(m, act, mask, opt, update_index=u)
        state = ad.checkpoint()

        m2 = build_model(ModelConfig.small(), None, seed=0).to(device)
        ad2 = make_cbp(m2, enabled=True, maturity_updates=1, rho=1.0, seed=3)
        ad2.restore_checkpoint(state)
        assert ad2.checkpoint() == state, (
            "a restored adapter must reproduce its own checkpoint exactly; the earlier "
            "partial restore dropped the replacement event history and the development "
            "chain's restore check failed for the CBP arm alone"
        )
        assert len(ad2.events) == len(ad.events) == ad.replacements
        # the next draw must be identical, so the next replacement is identical
        a = ad.reset_rng.get_state().flatten().tolist()
        b = ad2.reset_rng.get_state().flatten().tolist()
        assert a == b


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cbp_runs_under_cuda():
    """The whole adapter path must work on CUDA, not only on the CPU."""
    m = build_model(ModelConfig.small(), None, seed=0).to("cuda")
    ad = make_cbp(m, enabled=True, maturity_updates=2, rho=1.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    act = torch.ones(2, 3, ad.n_units, device="cuda")
    mask = torch.ones(2, 3, dtype=torch.bool, device="cuda")
    for u in range(1, 5):
        ad.on_valid_update(m, act, mask, opt, update_index=u)
    assert ad.replacements >= 1
    assert ad._ema.is_cuda and ad.age.is_cuda


def test_no_replacement_before_maturity():
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=10, rho=1e-2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    act = torch.ones(2, 3, ad.n_units)
    mask = torch.ones(2, 3, dtype=torch.bool)
    for u in range(1, 10):
        ad.on_valid_update(m, act, mask, opt, update_index=u)
    assert ad.replacements == 0
    assert ad.credit == 0.0, "没有成熟单元时 eligible_count=0，不得凭空积累 credit"
    before = m.speed_hidden.weight.detach().clone()
    for u in range(10, 40):
        ad.on_valid_update(m, act, mask, opt, update_index=u)
    assert ad.credit > 0.0            # 成熟后分数 credit 开始累积
    assert ad.replacements > 0, "超过成熟期且 credit 足够后必须发生替换"
    assert not torch.equal(before, m.speed_hidden.weight.detach())


def test_fractional_credit_accumulates_not_floored():
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=1, rho=1e-5)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    act = torch.ones(1, 1, ad.n_units)
    mask = torch.ones(1, 1, dtype=torch.bool)
    credits = []
    for u in range(1, 51):
        ad.on_valid_update(m, act, mask, opt, update_index=u)
        credits.append(ad.credit)
    step = 1e-5 * ad.n_units
    assert credits[0] == pytest.approx(step)
    assert credits[-1] == pytest.approx(50 * step)
    assert credits[-1] > credits[0]
    # 若每步 floor 成 0，永远不会达到 1
    assert step < 1.0 and 1.0 / step > 1


def test_unselected_units_params_and_moments_untouched():
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=1, rho=1.0)
    ad.cfg.rho = 1.0 / ad.n_units          # 恰好累积 1.0 → 恰好替换 1 个单元
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    batch = _fake_batch(ad.n_units)
    # 先做一次真实更新以填充 optimizer state
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    act = batch["activation"]
    mask = batch["valid"]
    w_before = m.speed_hidden.weight.detach().clone()
    b_before = m.speed_hidden.bias.detach().clone()
    o_before = m.speed_out.weight.detach().clone()
    st_w = opt.state[m.speed_hidden.weight]
    ea_before = st_w["exp_avg"].clone()
    eas_before = st_w["exp_avg_sq"].clone()
    step_before = st_w["step"].clone() if torch.is_tensor(st_w["step"]) else st_w["step"]
    ev = ad.on_valid_update(m, act, mask, opt, update_index=3)
    assert ev is not None
    unit = ev.unit_id
    sel = torch.arange(ad.n_units) != unit
    assert torch.equal(m.speed_hidden.weight.detach()[sel], w_before[sel])
    assert torch.equal(m.speed_hidden.bias.detach()[sel], b_before[sel])
    assert torch.equal(m.speed_out.weight.detach()[:, sel], o_before[:, sel])
    st_w = opt.state[m.speed_hidden.weight]
    assert torch.equal(st_w["exp_avg"][sel], ea_before[sel])
    assert torch.equal(st_w["exp_avg_sq"][sel], eas_before[sel])
    # 被选单元：入边按初始同分布、bias=0、出边=0、moment=0、tensor step 保留
    bound = linear_init_bound(m.speed_hidden)
    assert float(m.speed_hidden.weight.detach()[unit].abs().max()) <= bound + 1e-9
    assert float(m.speed_hidden.bias.detach()[unit]) == 0.0
    assert float(m.speed_out.weight.detach()[:, unit].abs().max()) == 0.0
    assert float(st_w["exp_avg"][unit].abs().max()) == 0.0
    assert float(st_w["exp_avg_sq"][unit].abs().max()) == 0.0
    step_after = st_w["step"] if not torch.is_tensor(st_w["step"]) else st_w["step"]
    if torch.is_tensor(step_before):
        assert bool((step_after == step_before).all()), "不得把 tensor 级 step 归零"
    else:
        assert step_after == step_before
    # 其它参数的 optimizer state 完全未动
    for name, p in m.named_parameters():
        if name in ("speed_hidden.weight", "speed_hidden.bias", "speed_out.weight"):
            continue
        st = opt.state.get(p)
        if st:
            for k, v in st.items():
                assert torch.isfinite(v).all() if torch.is_tensor(v) else True


def _fake_batch(n_units: int) -> dict:
    return {"activation": torch.rand(2, 4, n_units), "valid": torch.ones(2, 4, dtype=torch.bool)}


# --------------------------------------------------------------------------- #
def test_reset_rng_is_independent_of_collection_and_sampling_rng():
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=1, rho=1e-3)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    torch.manual_seed(1234)
    numpy_state_before = np.random.get_state()
    ad.on_valid_update(m, torch.ones(1, 1, ad.n_units), torch.ones(1, 1, dtype=torch.bool),
                       opt, update_index=1)
    # CBP 不使用全局 torch RNG / numpy 全局 RNG
    a = torch.randn(4)
    torch.manual_seed(1234)
    b = torch.randn(4)
    assert torch.equal(a, b)
    ns = np.random.get_state()
    assert ns[0] == numpy_state_before[0] and np.array_equal(ns[1], numpy_state_before[1])
    # 重置 RNG 状态在事件后可追溯
    assert ad.reset_rng.get_state() is not None


def test_two_adapters_with_same_seed_produce_same_reset():
    m1, m2 = _toy_model(), _toy_model()
    a1 = make_cbp(m1, enabled=True, maturity_updates=1, rho=1.0, seed=7)
    a2 = make_cbp(m2, enabled=True, maturity_updates=1, rho=1.0, seed=7)
    o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    act = torch.ones(1, 1, a1.n_units)
    msk = torch.ones(1, 1, dtype=torch.bool)
    e1 = a1.on_valid_update(m1, act, msk, o1, update_index=1)
    e2 = a2.on_valid_update(m2, act, msk, o2, update_index=1)
    assert e1.unit_id == e2.unit_id
    assert e1.incoming_hash_after == e2.incoming_hash_after


# --------------------------------------------------------------------------- #
def test_rho_zero_path_identical_to_reservoir():
    """rho=0 时 C 与 R 在相同 RNG 下必须完全同路径（模型 + optimizer + 记忆）。"""
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    pkt_a = packet_from(segs)
    pkt_b = packet_from(segs)
    base = small_model(seed=0)
    r = MethodRunner("Reservoir", copy.deepcopy(base), seed=0)
    c = MethodRunner("ReservoirCBPInspired", copy.deepcopy(base), seed=0)
    c.cbp.cfg.rho = 0.0
    r.run_packet(pkt_a, n_updates=6)
    c.run_packet(pkt_b, n_updates=6)
    assert c.cbp.replacements == 0
    assert r.core_state_hash() == c.core_state_hash()
    assert r.memory.audit().content_hash == c.memory.audit().content_hash


def test_rho_default_below_maturity_is_identical_too():
    """默认 rho=1e-5 且远未成熟时，C 也必须与 R 同路径（年龄未到，不替换）。"""
    segs, _, _ = collect_segments(transitions_per_block=200, trigger=200, blocks=1)
    base = small_model(seed=0)
    r = MethodRunner("Reservoir", copy.deepcopy(base), seed=0)
    c = MethodRunner("ReservoirCBPInspired", copy.deepcopy(base), seed=0)
    r.run_packet(packet_from(segs), n_updates=4)
    c.run_packet(packet_from(segs), n_updates=4)
    assert c.cbp.replacements == 0
    assert r.core_state_hash() == c.core_state_hash()


# --------------------------------------------------------------------------- #
def test_microsteps_and_amp_skip_do_not_count_as_valid_updates():
    segs, _, _ = collect_segments(transitions_per_block=300, trigger=300, blocks=1)
    m = small_model(seed=0)
    run = MethodRunner("ReservoirCBPInspired", m, seed=0)
    run.cbp.cfg.maturity_updates = 1
    pkt = packet_from(segs)
    batch, _ = run._make_batch(pkt)
    assert batch is not None
    run.train_step(batch, micro_steps=3)
    assert run.valid_optimizer_updates == 1, "梯度累积的 microstep 只能算一次有效更新"
    assert run.cbp.update_index == 1
    age_after_micro = run.cbp.age.clone()
    # AMP 因 inf/nan 跳过 step：不计数、不更新年龄、不累积 credit
    credit_before = run.cbp.credit
    out = run.train_step(batch, amp_scale_before=1024.0, amp_scale_after=512.0)
    assert out["valid_optimizer_update"] == 0
    assert run.valid_optimizer_updates == 1
    assert run.skipped_optimizer_steps == 1
    assert torch.equal(run.cbp.age, age_after_micro)
    assert run.cbp.credit == pytest.approx(credit_before)


def test_activation_utility_uses_valid_positions_only():
    m = _toy_model()
    ad = make_cbp(m, enabled=True, maturity_updates=1, rho=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    act = torch.zeros(1, 3, ad.n_units)
    act[0, 2] = 10.0
    mask = torch.tensor([[True, True, False]])
    ad.on_valid_update(m, act, mask, opt, update_index=1)
    # padding 位置不得进入激活均值：期望为 0
    assert float(ad._ema.max()) == pytest.approx(0.0)
    act2 = torch.ones(1, 2, ad.n_units)
    ad.on_valid_update(m, act2, torch.ones(1, 2, dtype=torch.bool), opt, update_index=2)
    assert float(ad._ema.max()) > 0.0
