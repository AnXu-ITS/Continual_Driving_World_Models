"""比较协议修复的验收测试（对应审查 gate G1/G2/G3/G4/G6/G7 + 数值细节）。

不依赖 SUMO，全部在 toy env / 构造输入上运行。
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.env.toy_env import RampMergeEnv, InitCondition, OBS_DIM, ACT_DIM
from src.env.toy_env import I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT
from src.model.world_model import WorldModel, conditional_nll, LEARNED_DIMS
from src.model.planner import Planner, cost_from_gaps
from src.model.buffer import Segment, make_buffer
from src.training.data import transitions_to_segments, Transition
from src.training.identifiability import (_verdict, VERDICT_BROKEN, VERDICT_INSUFFICIENT,
                                          VERDICT_UNIDENTIFIABLE)
from src.eval.audit_matrix import forgetting_drop_E, forgetting_drop_S
from src.eval.ranking_diagnostic import (collect_decision_points, evaluate_candidates,
                                         DecisionPoint)


# --------------------------------------------------------------------------- #
# G1 时序数据：不跨 reset、使用真实 next_obs
# --------------------------------------------------------------------------- #
def _synth_episode(ep: int, start: int, n: int, terminated_last: bool) -> list:
    out = []
    for i in range(n):
        out.append(Transition(ep, i, np.full(OBS_DIM, float(start + i)), 1.0,
                              np.full(OBS_DIM, float(start + i + 1)),
                              (i == n - 1) and terminated_last, False))
    return out


def test_no_cross_reset_windows_and_real_next_obs():
    rng = np.random.default_rng(0)
    # episode 0: 0..29（终止）；episode 1: 100..129（审计反例的"3→4→100→101"路径）
    ep0 = _synth_episode(0, 0, 30, True)
    ep1 = _synth_episode(1, 100, 30, False)
    segs, rep = transitions_to_segments(ep0 + ep1, rng, seq_len=25)
    assert rep.n_episodes_usable == 2 and len(segs) == 2
    for s in segs:
        for t in range(s.obs.shape[0] - 1):
            # 目标必须是真实 next_obs（递增 1），绝不能出现 4→100 的跨 episode 跳变
            assert abs(s.obs[t + 1, 0] - s.obs[t, 0] - 1.0) < 1e-9, \
                "目标不是真实 next_obs 或跨 episode"


def test_short_episodes_excluded_and_counted():
    rng = np.random.default_rng(0)
    ep = _synth_episode(0, 0, 10, True)   # 长度 10 < 26 → 排除
    segs, rep = transitions_to_segments(ep, rng, seq_len=25)
    assert len(segs) == 0 and rep.n_episodes_excluded == 1


# --------------------------------------------------------------------------- #
# G2 真实历史：历史进入模型、候选分支隔离
# --------------------------------------------------------------------------- #
def test_history_enters_model():
    m = WorldModel(OBS_DIM, ACT_DIM, hidden=16)
    h1 = m.encode_history(np.zeros((11, OBS_DIM), np.float32), np.zeros((10, 1), np.float32))
    h2 = m.encode_history(np.ones((11, OBS_DIM), np.float32), np.ones((10, 1), np.float32))
    assert not torch.allclose(h1, h2)


def test_batch_rollout_branch_isolation():
    m = WorldModel(OBS_DIM, ACT_DIM, hidden=16)
    torch.manual_seed(0)
    obs0 = np.zeros((3, OBS_DIM), np.float32)
    acts = np.random.RandomState(0).randn(3, 10, 1).astype(np.float32)
    h = torch.randn(1, 16)
    out_batch = m.rollout(obs0, acts, h0=h)               # (3, 11, dim)
    for i in range(3):
        out_i = m.rollout(obs0[i], acts[i], h0=h)          # (11, dim)
        assert np.allclose(out_batch[i], out_i, atol=1e-5)


def test_flag_dims_deterministic_in_rollout():
    # l_e / intent 在部署展开中必须是确定性来源，而非无监督网络输出反馈到循环状态。
    m = WorldModel(OBS_DIM, ACT_DIM, hidden=8)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()          # 网络原始输出 = denorm(0) = obs_mean（l_e 会是 0.5，intent 0.5）
    obs0 = np.zeros(OBS_DIM, np.float32)
    obs0[I_LE] = 0.0           # 未合并
    obs0[I_XT] = -1.0          # 距 trailing 1m（接近区内）
    obs0[I_VE] = 12.5
    obs0[I_VT] = 12.5
    obs0[I_VL] = 12.5
    traj = m.rollout(obs0, np.zeros((3, 1), np.float32))   # (4, dim)
    assert np.allclose(traj[:, I_LE], 0.0)                 # l_e 保留，而非网络输出 0.5
    assert set(np.round(traj[:, I_INTENT]).tolist()) <= {0.0, 1.0}
    assert traj[1, I_INTENT] == 1.0                        # -gap=1 < APPROACH_M → intent=1


# --------------------------------------------------------------------------- #
# G3 模型接口：被覆盖输出头不再进入主损失
# --------------------------------------------------------------------------- #
def test_overridden_heads_do_not_change_conditional_nll():
    torch.manual_seed(0)
    a = WorldModel(OBS_DIM, ACT_DIM, hidden=16)
    b = deepcopy(a)
    with torch.no_grad():
        # 只改被运动学覆盖的 4 个原始均值输出头（x_e, v_e, gap_trail, gap_lead）
        b.decoder[-1].bias[[I_XE, I_VE, I_XT, I_XL]] += 5.0
    obs = torch.randn(2, 11, OBS_DIM)
    act = torch.randn(2, 10, 1)
    na = conditional_nll(a, obs, act, burn_in=0).item()
    nb = conditional_nll(b, obs, act, burn_in=0).item()
    assert abs(na - nb) < 1e-5, (na, nb)
    # 部署 rollout 也必须完全一致
    obs0 = np.zeros(OBS_DIM, np.float32)
    acts = np.zeros((5, 1), np.float32)
    ra = a.rollout(obs0, acts)
    rb = b.rollout(obs0, acts)
    assert np.allclose(ra, rb, atol=1e-6)


# --------------------------------------------------------------------------- #
# 数值细节：条件 NLL 含 1/2
# --------------------------------------------------------------------------- #
def test_nll_half_factor():
    m = WorldModel(OBS_DIM, ACT_DIM, hidden=8, min_std=0.01)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
    mean = m.obs_mean.cpu().numpy()
    obs = torch.as_tensor(np.broadcast_to(mean, (1, 11, OBS_DIM)).copy(), dtype=torch.float32)
    act = torch.zeros((1, 10, 1))
    val = conditional_nll(m, obs, act, burn_in=0).item()
    expected = 0.5 * np.log(2 * np.pi)
    assert abs(val - expected) < 1e-4, (val, expected)


# --------------------------------------------------------------------------- #
# G4 维护策略：字节预算、真实淘汰/替换、内容/年龄分化
# --------------------------------------------------------------------------- #
def _seg(i: int) -> Segment:
    return Segment(obs=np.full((26, OBS_DIM), float(i), dtype=np.float64),
                   act=np.full((25, 1), float(i), dtype=np.float32))


def test_buffer_eviction_and_divergence():
    capacity = 9000  # 每 segment ≈1764B → ~5 slots
    fifo = make_buffer("fifo", capacity)
    res = make_buffer("reservoir", capacity, seed=1)
    for i in range(60):
        fifo.add(_seg(i), phase=("A" if i < 30 else "B"))
        res.add(_seg(i), phase=("A" if i < 30 else "B"))
    fa = fifo.audit()
    ra = res.audit()
    assert fa.evictions > 0                       # FIFO 真实淘汰
    assert ra.replacements > 0                    # reservoir 真实替换
    assert fa.buffer_payload_bytes <= capacity + 1
    assert ra.buffer_payload_bytes <= capacity + 1
    # 内容与年龄分布必须分化
    assert fa.buffer_content_hash != ra.buffer_content_hash
    assert fa.segment_age_distribution != ra.segment_age_distribution
    # reservoir 保留早期来源（A 阶段）成员，FIFO 已被近期（B）挤掉
    assert ra.source_phase_distribution.get("A", 0) > 0


# --------------------------------------------------------------------------- #
# G6 可辨识性 verdict 三态化
# --------------------------------------------------------------------------- #
def test_verdict_does_not_default_pass():
    # 连带标签上界都没学会：BROKEN（旧代码会判"充分"）
    assert _verdict(0.0, 100.0, 100.0, False) == VERDICT_BROKEN
    # 学会但无充分证据：INSUFFICIENT
    assert _verdict(0.0, 100.0, 50.0, True) == VERDICT_INSUFFICIENT
    # 带标签上界显著更好（gap=40 > 0.5*improvement=25）：UNIDENTIFIABLE
    assert _verdict(40.0, 100.0, 50.0, True) == VERDICT_UNIDENTIFIABLE


# --------------------------------------------------------------------------- #
# 行为下降符号
# --------------------------------------------------------------------------- #
def test_forgetting_signs():
    E = np.array([[1.0, 2.0], [1.5, 2.0], [1.2, 2.0]])   # E 越大越差
    S = np.array([[0.9, 0.8], [0.6, 0.8], [0.7, 0.8]])   # S 越大越好
    assert abs(forgetting_drop_E(E)[1, 0] - 0.5) < 1e-9
    assert abs(forgetting_drop_S(S)[1, 0] - 0.3) < 1e-9


# --------------------------------------------------------------------------- #
# G7 候选审计：相同前缀重放 + 候选顺序置换不变
# --------------------------------------------------------------------------- #
def test_prefix_replay_and_permutation_invariance():
    cfg = Config()
    cfg.model.hidden = 16
    cfg.eval.audit_repeats_per_candidate = 1
    env = RampMergeEnv(max_steps=80)
    dps = collect_decision_points(env, "A", cfg, seed=0, n_states=3, max_episodes=200)
    assert dps, "未采集到决策点"
    dp = dps[0]
    # 相同前缀重放：reset + step(prefix) 复现决策点观测
    env.reset(dp.regime, dp.init)
    for a in dp.prefix_actions:
        _, done, _ = env.step(a)
        assert not done
    assert np.allclose(env.state, dp.obs, atol=1e-9)

    m = WorldModel(OBS_DIM, ACT_DIM, hidden=16)
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    n = planner.n_profiles
    out = evaluate_candidates(m, planner, env, dp, cfg)
    perm = list(reversed(range(n)))
    out_perm = evaluate_candidates(m, planner, env, dp, cfg, candidate_order=perm)
    assert np.allclose(out["env_costs"], out_perm["env_costs"], equal_nan=True)
    # 分支执行完整 H 步（不是只取首步）：env_costs 与每个候选的完整序列对应
    assert out["env_costs"].shape == (n,)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} protocol tests passed")
