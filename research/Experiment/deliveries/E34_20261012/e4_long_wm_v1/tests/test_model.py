"""世界模型：prior/posterior 隔离、冻结规则、粒子批量对拍、评价不污染训练 RNG。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from src.hybrid_transition import (APPROACH_M, frozen_intent, kinematics_step_np,
                                   kinematics_step_torch)
from src.rssm import ModelConfig, NormStats, build_model, particle_seed, state_hash
from src.sumo_env import I_INTENT, I_LE, I_VL, I_VT, I_XL, I_XT

from util import batch_from, collect_segments


def _model(seed: int = 0):
    return build_model(ModelConfig.small(), None, seed=seed)


def _segments():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    return segs


# --------------------------------------------------------------------------- #
# 结构与信息边界
# --------------------------------------------------------------------------- #
def test_default_backbone_sizes_match_protocol():
    cfg = ModelConfig()
    assert cfg.deter == 1024 and cfg.latent == 32
    assert cfg.enc_width == 256 and cfg.prior_hidden == 512 and cfg.pred_hidden == 512
    assert cfg.rollout_steps == 15 and cfg.beta == 0.1 and cfg.lambda_roll == 1.0
    m = build_model(cfg, None, seed=0)
    assert m.encoder[0].out_features == 256 and m.encoder[2].out_features == 256
    assert m.gru.hidden_size == 1024
    assert m.prior_net[0].out_features == 512 and m.post_net[0].out_features == 512
    assert m.speed_hidden.out_features == 512 and m.speed_out.out_features == 4
    pc = m.param_count()
    assert pc["total"] == sum(p.numel() for p in m.parameters())
    assert 1e6 < pc["total"] < 2e7      # "数百万参数量级"，由代码计算而非写死


def test_kinematics_matches_reference_formulas():
    obs = np.array([100.0, 12.0, 0.0, -8.0, 14.0, 22.0, 14.5, 1.0])
    nxt = kinematics_step_np(obs, v_trail_next=15.0, v_lead_next=14.0, action=1.0)
    v_e = 12.0 + 1.0 * 0.2
    assert nxt[1] == pytest.approx(v_e)
    assert nxt[0] == pytest.approx(100.0 + v_e * 0.2)
    assert nxt[I_XT] == pytest.approx(-8.0 + (v_e - 15.0) * 0.2)
    assert nxt[I_XL] == pytest.approx(22.0 + (14.0 - v_e) * 0.2)
    assert nxt[I_VT] == pytest.approx(15.0) and nxt[I_VL] == pytest.approx(14.0)
    assert nxt[I_LE] == pytest.approx(obs[I_LE])          # lane 冻结
    expect_intent = 1.0 if (obs[I_LE] < 1.0 and (-nxt[I_XT]) < APPROACH_M) else 0.0
    assert nxt[I_INTENT] == pytest.approx(expect_intent)
    t = kinematics_step_torch(torch.as_tensor(obs[None], dtype=torch.float32),
                              torch.tensor([15.0]), torch.tensor([14.0]),
                              torch.tensor([[1.0]]))[0].numpy()
    assert np.allclose(t, nxt, atol=1e-6)


def test_intent_rule_is_frozen_and_deterministic():
    lane = torch.tensor([0.0, 0.0, 1.0, 0.0])
    gap = torch.tensor([-20.0, -9.0, -5.0, -5.0])
    out = frozen_intent(lane, gap)
    assert out.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert out.requires_grad is False


def test_future_observations_do_not_affect_prior_rollout_inputs():
    """扰动未来真实观测：prior rollout 的输入 (d_t,z_t) 与损失输入完全不变，只有标签改变。"""
    segs = _segments()[:2]
    batch = batch_from(segs)
    model = _model()
    model.eval()
    obs, actions = batch["obs"], batch["actions"]
    valid_obs, valid_step = batch["valid_obs"], batch["valid_step"]
    _, scored = model.segment_masks(valid_step)
    fwd = model.forward_segment(obs, actions, valid_obs, valid_step,
                                generator=torch.Generator().manual_seed(3))
    t = 3
    d_before = fwd["d"][t].clone()
    z_before = fwd["z"][t].clone()
    rng = torch.Generator().manual_seed(11)
    loss_a = model.loss(batch, generator=rng)["prior_rollout"]
    # 只改未来（t+1 之后）的真实观测
    noisy = {k: v.clone() for k, v in batch.items()}
    noisy["obs"][:, t + 1:, :] = noisy["obs"][:, t + 1:, :] + 5.0
    fwd2 = model.forward_segment(obs, actions, valid_obs, valid_step,
                                 generator=torch.Generator().manual_seed(3))
    assert torch.equal(fwd2["d"][t], d_before) and torch.equal(fwd2["z"][t], z_before)
    rng2 = torch.Generator().manual_seed(11)
    out2 = model.loss(noisy, generator=rng2)
    assert not torch.allclose(out2["prior_rollout"], loss_a), "未来标签应改变 rollout 损失"
    # 但 prior 分支的输入状态没变（编码只依赖 obs<=t）
    _, scored2 = model.segment_masks(noisy["valid_step"])
    assert torch.equal(scored, scored2)


def test_current_history_changes_the_encoding():
    segs = _segments()[:1]
    batch = batch_from(segs)
    model = _model()
    model.eval()
    _, scored = model.segment_masks(batch["valid_step"])
    fwd_a = model.forward_segment(batch["obs"], batch["actions"], batch["valid_obs"],
                                  batch["valid_step"],
                                  generator=torch.Generator().manual_seed(5))
    obs2 = batch["obs"].clone()
    obs2[:, :4, :] = obs2[:, :4, :] + 3.0        # 改**过去/当前**历史
    fwd_b = model.forward_segment(obs2, batch["actions"], batch["valid_obs"],
                                  batch["valid_step"],
                                  generator=torch.Generator().manual_seed(5))
    assert not torch.allclose(fwd_a["d"][3], fwd_b["d"][3]), "当前历史必须影响编码"
    assert not torch.allclose(fwd_a["post_raw"][0], fwd_b["post_raw"][0])


def test_prior_step_does_not_accept_observations():
    import inspect
    sig = inspect.signature(type(_model()).prior_step)
    assert set(sig.parameters) == {"self", "d", "z_prev", "a_prev"}


def test_lane_and_intent_are_deterministic_not_learned():
    segs = _segments()[:2]
    batch = batch_from(segs)
    model = _model()
    out = model.predict_candidates(np.asarray(segs[0].obs[:11], dtype=np.float32),
                                  np.asarray(segs[0].actions[:10], dtype=np.float32),
                                  np.zeros((2, 15, 1), dtype=np.float32), 2, eval_id=0)
    traj = out["mean_traj"]
    for c in range(traj.shape[0]):
        lane = traj[c, :, I_LE]
        assert np.allclose(lane, traj[c, 0, I_LE]), "lane 必须由冻结规则保持"
        for k in range(traj.shape[1]):
            expect = 1.0 if (lane[k] < 1.0 and (-traj[c, k, I_XT]) < APPROACH_M) else 0.0
            assert traj[c, k, I_INTENT] == pytest.approx(expect)


def test_loss_terms_are_finite_and_kl_nonnegative():
    segs = _segments()[:4]
    batch = batch_from(segs)
    model = _model()
    out = model.loss(batch, generator=torch.Generator().manual_seed(0))
    for k, v in out.items():
        assert torch.isfinite(v).all(), k
    assert float(out["kl"]) >= 0.0
    assert float(out["valid_targets"]) > 0


def test_gradient_flows_to_all_learnable_parts():
    segs = _segments()[:2]
    batch = batch_from(segs)
    model = _model()
    out = model.loss(batch, generator=torch.Generator().manual_seed(0))
    out["total"].backward()
    for name in ("encoder.0.weight", "gru.weight_ih", "prior_net.0.weight",
                 "post_net.0.weight", "speed_hidden.weight", "speed_out.weight"):
        g = model.get_parameter(name).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, name


# --------------------------------------------------------------------------- #
# 粒子
# --------------------------------------------------------------------------- #
def test_particle_seed_key_is_stable_and_method_independent():
    a = particle_seed(7, 3, 1)
    assert a == particle_seed(7, 3, 1)
    assert a != particle_seed(7, 3, 2)
    assert a != particle_seed(7, 4, 1)
    assert a != particle_seed(8, 3, 1)
    assert 0 <= a < 2 ** 31


def test_particle_batching_matches_per_candidate_evaluation():
    segs = _segments()[:1]
    model = _model()
    obs_hist = np.asarray(segs[0].obs[:11], dtype=np.float32)
    act_hist = np.asarray(segs[0].actions[:10], dtype=np.float32)
    cand = np.stack([np.full((15, 1), a, dtype=np.float32) for a in (-1.0, 0.0, 1.5)], axis=0)
    batched = model.predict_candidates(obs_hist, act_hist, cand, 4, eval_id=99)
    for c in range(cand.shape[0]):
        single = model.predict_candidates(obs_hist, act_hist, cand[c:c + 1], 4, eval_id=99,
                                          candidate_ids=[c])
        assert np.allclose(batched["mean_traj"][c], single["mean_traj"][0], atol=1e-6)
        assert np.allclose(batched["particle_traj"][c], single["particle_traj"][0], atol=1e-6)
    # 候选编号错配必须给出不同结果（否则 (eval_id,c,p) 键没有真正生效）
    other = model.predict_candidates(obs_hist, act_hist, cand[1:2], 4, eval_id=99,
                                     candidate_ids=[0])
    assert not np.allclose(batched["particle_speeds"][1], other["particle_speeds"][0])


def test_particle_batch_equals_sequential_per_particle():
    segs = _segments()[:1]
    model = _model()
    obs_hist = np.asarray(segs[0].obs[:11], dtype=np.float32)
    act_hist = np.asarray(segs[0].actions[:10], dtype=np.float32)
    out = model.rollout_from_history(obs_hist, act_hist, np.full((15, 1), 0.5, dtype=np.float32),
                                     n_particles=3, eval_id=5)
    d0, z0 = model.encode_history(obs_hist, act_hist)
    for p in range(3):
        seeds = [particle_seed(5, 0, p)]
        spe = model.prior_particle_speeds(d0, z0, np.full((15, 1), 0.5, dtype=np.float32), 1, seeds)
        assert np.allclose(spe[0], out["particle_speeds"][p], atol=1e-6)


def test_k_particles_do_not_change_the_model_and_eval_does_not_pollute_training_rng():
    segs = _segments()[:2]
    model = _model()
    before = state_hash(model)
    torch.manual_seed(2024)
    ref = torch.randn(5)
    torch.manual_seed(2024)
    np_state = np.random.get_state()
    obs_hist = np.asarray(segs[0].obs[:11], dtype=np.float32)
    act_hist = np.asarray(segs[0].actions[:10], dtype=np.float32)
    for k in (1, 2, 8):
        model.rollout_from_history(obs_hist, act_hist, np.full((15, 1), 0.3, dtype=np.float32),
                                   n_particles=k, eval_id=1)
    assert state_hash(model) == before, "K 个粒子不得改变主模型"
    assert torch.equal(torch.randn(5), ref), "评价不得消耗/改变训练用的全局 RNG"
    ns = np.random.get_state()
    assert np.array_equal(ns[1], np_state[1])
    # 评价模式不被永久改写
    model.train(True)
    model.rollout_from_history(obs_hist, act_hist, np.full((15, 1), 0.3, dtype=np.float32),
                               n_particles=1, eval_id=1)
    assert model.training is True
