"""探针隔离与三模式：主 learner 状态前后完全一致、fresh optimizer、carry 可追溯。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from src.cbp_adapter import make_cbp
from src.probe_runner import (PROBE_MODES, ProbeRunner, ProbeSpec, aulc_rows, curve_from_records,
                              delta_P_rows, make_batch_index)
from src.rssm import ModelConfig, build_model, state_hash
from src.train import MethodRunner
from src.replay import Segment

from util import collect_segments, packet_from, small_model


def _probe_setup(updates=(0, 2, 4)):
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    adapt = segs[:8]
    spec = ProbeSpec(probe_id="P1", ages=(0, 4), update_points=updates, batch_segments=4,
                     seed=1, n_particles=2)
    return segs, adapt, spec


def _cheap_eval(scale: float = 1.0):
    """便宜且确定性的评分函数（不依赖固定面板）——单元测试只验证隔离与流程。"""
    def fn(model):
        with torch.no_grad():
            v = torch.tensor(0.0)
            for p in model.parameters():
                v = v + (p.detach() ** 2).sum()
        return float(v) * scale
    return fn


def test_standard_probe_leaves_full_main_learner_state_unchanged():
    segs, adapt, spec = _probe_setup()
    run = MethodRunner("ReservoirCBPInspired", small_model(seed=0), seed=0)
    run.cbp.cfg.maturity_updates = 1
    run.cbp.cfg.rho = 1.0
    pkt = packet_from(segs)
    run.run_packet(pkt, n_updates=4)
    hash_before = run.state_hash()
    state = {k: v.detach().clone() for k, v in run.model.state_dict().items()}
    opt_state = copy.deepcopy(run.optimizer.state_dict())
    rng_before = run.replay_rng.bit_generator.state
    runner = ProbeRunner(spec, eval_fn=_cheap_eval())
    recs = runner.run_standard(main_state_dict=state, adapt=adapt, panel=None,
                              main_state_hash_fn=run.state_hash,
                              main_checkpoint_hash="ckpt0", age=0)
    assert run.state_hash() == hash_before, "标准探针污染了主 learner 状态"
    assert [r.update_index for r in recs] == list(spec.update_points)
    assert all(r.main_state_hash_before == r.main_state_hash_after == hash_before for r in recs)
    assert all(r.optimizer_origin == "fresh_adamw_constant_lr" for r in recs)
    assert all(r.probe_mode == "standard" for r in recs)
    # 主 optimizer 与 RNG 逐位未变
    after = run.optimizer.state_dict()
    for k, v in opt_state["state"].items():
        for kk, vv in v.items():
            a = after["state"][k][kk]
            if torch.is_tensor(vv):
                assert torch.equal(a, vv)
            else:
                assert a == vv
    assert run.replay_rng.bit_generator.state["state"]["state"] == \
        rng_before["state"]["state"]
    # 探针副本没有被写回主模型
    assert state_hash(run.model) == state_hash_of(state)


def state_hash_of(sd: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for name, p in sorted(sd.items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def test_standard_probe_raises_if_main_state_changes():
    segs, adapt, spec = _probe_setup(updates=(0, 2))
    model = small_model(seed=0)
    calls = {"n": 0}

    def hashing():
        calls["n"] += 1
        return "hash-a" if calls["n"] == 1 else "hash-b"

    runner = ProbeRunner(spec, eval_fn=_cheap_eval())
    with pytest.raises(AssertionError):
        runner.run_standard(main_state_dict={k: v.clone() for k, v in model.state_dict().items()},
                            adapt=adapt, panel=None, main_state_hash_fn=hashing)


def test_carryopt_records_optimizer_origin_and_is_isolated():
    segs, adapt, spec = _probe_setup(updates=(0, 2))
    run = MethodRunner("Reservoir", small_model(seed=0), seed=0)
    run.run_packet(packet_from(segs), n_updates=3)
    before = run.state_hash()
    state = {k: v.detach().clone() for k, v in run.model.state_dict().items()}
    runner = ProbeRunner(spec, eval_fn=_cheap_eval())
    recs = runner.run_carryopt(main_state_dict=state,
                               main_optimizer_state=copy.deepcopy(run.optimizer.state_dict()),
                               adapt=adapt, panel=None, main_state_hash_fn=run.state_hash,
                               main_checkpoint_hash="ckpt", age=20)
    assert all("carried_adamw_moments_from_main" in r.optimizer_origin for r in recs)
    assert all(r.probe_mode == "carryopt" for r in recs)
    assert run.state_hash() == before


def test_fresh_weight_probe_trains_once_and_reuses_across_ages():
    segs, adapt, spec = _probe_setup(updates=(0, 2, 4))
    model = small_model(seed=0)
    runner = ProbeRunner(spec, eval_fn=_cheap_eval())
    recs = runner.run_fresh_weight(arch_state_dict=model.state_dict(), adapt=adapt, panel=None,
                                  age_tag="fresh")
    assert [r.probe_mode for r in recs] == ["fresh_weight"] * 3
    assert all(r.main_checkpoint_hash == "" for r in recs)
    assert all(r.optimizer_origin == "fresh_random_init_no_A_pretrain" for r in recs)


def test_all_ages_get_identical_data_order():
    idx1 = make_batch_index(10, 500, 32, seed=3)
    idx2 = make_batch_index(10, 500, 32, seed=3)
    assert np.array_equal(idx1, idx2)
    assert idx1.shape == (500, 32)
    assert idx1.min() >= 0 and idx1.max() < 10
    assert not np.array_equal(idx1, make_batch_index(10, 500, 32, seed=4))


def test_probe_adapt_data_does_not_enter_main_buffer():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    adapt = segs[:3]
    main = [s for s in segs[3:]]
    run = MethodRunner("Reservoir", small_model(seed=0), seed=0)
    run.run_packet(packet_from(main), n_updates=2)
    keys = {s.admission_key() for s in run.memory.segments}
    assert keys.isdisjoint({s.admission_key() for s in adapt})


def test_probe_curve_and_delta_P_flow():
    segs, adapt, spec = _probe_setup(updates=(0, 2, 4))
    model = small_model(seed=0)
    runner = ProbeRunner(spec, eval_fn=_cheap_eval())
    rows = []
    for method, scale in (("Reservoir", 1.0), ("ReservoirCBPInspired", 0.5)):
        for age in (0, 20):
            sd = {k: v.clone() for k, v in model.state_dict().items()}
            recs = runner.run_standard(
                main_state_dict=sd, adapt=adapt, panel=None,
                main_state_hash_fn=lambda: "static", main_checkpoint_hash=f"{method}-{age}",
                age=age, probe_id="P1")
            rows.append({"seed": 1, "order": "O1", "probe": "P1", "method": method,
                         "age": age, "aulc": curve_from_records(
                             recs, spec.update_points, U=spec.update_points[-1])["aulc"]})
    assert {r["method"] for r in rows} == {"Reservoir", "ReservoirCBPInspired"}
    dp = delta_P_rows(rows)
    assert len(dp) == 1
    assert all(np.isfinite(list(dp.values())))


def test_probe_modes_constant():
    assert PROBE_MODES == ("standard", "carryopt", "fresh_weight")
    assert ProbeSpec().ages == (0, 4, 8, 12, 20)
    assert ProbeSpec().update_points == (0, 50, 100, 250, 500)
    assert ProbeSpec().U == 500 and ProbeSpec().batch_segments == 32
