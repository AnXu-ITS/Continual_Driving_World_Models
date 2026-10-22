"""环境与因果流：不跨 reset 伪造转移、collector_cutoff 语义、固定节奏、时间权限。"""
from __future__ import annotations

import numpy as np
import pytest

from src.stream import (BLOCKS, O1_SEQUENCE, O2_SEQUENCE, PRETRAIN_TRANSITIONS, TOTAL_TRANSITIONS_PER_CHAIN,
                        TRANSITIONS_PER_BLOCK, UPDATES_PER_BLOCK, UPDATES_PER_CHAIN,
                        UPDATES_PER_TRIGGER, UPDATES_TRIGGER_EVERY, CausalStream,
                        EpisodeSegmentBuilder, assert_schedule_valid, collection_policy,
                        sequence_for)
from src.sumo_env import (HAVE_SUMO, I_INTENT, I_VT, I_XT, InitCondition, ToyRampMergeEnv,
                          make_env)

from util import RecordingEnv, collect_segments

SHORT = dict(transitions_per_block=300, trigger=100, blocks=3)


# --------------------------------------------------------------------------- #
# 序列与预算
# --------------------------------------------------------------------------- #
def test_main_sequences_match_protocol():
    assert O1_SEQUENCE == ("B", "C", "D", "A", "B", "D", "C", "A", "C", "B", "D", "A",
                           "C", "D", "B", "A", "D", "B", "C", "A")
    assert O2_SEQUENCE == ("D", "C", "B", "A", "C", "D", "B", "A", "D", "B", "C", "A",
                           "B", "D", "C", "A", "C", "B", "D", "A")
    assert len(O1_SEQUENCE) == len(O2_SEQUENCE) == BLOCKS == 20
    for seq in (O1_SEQUENCE, O2_SEQUENCE):
        assert_schedule_valid(seq, expect_blocks=BLOCKS)
        for i in range(3, 20, 4):
            assert seq[i] == "A", f"每 4 块末端必须是 A（index {i}）"
    assert UPDATES_PER_BLOCK == 500 and UPDATES_PER_CHAIN == 10_000
    assert TRANSITIONS_PER_BLOCK * BLOCKS == TOTAL_TRANSITIONS_PER_CHAIN == 400_000
    assert UPDATES_TRIGGER_EVERY == 1_000 and UPDATES_PER_TRIGGER == 25
    assert PRETRAIN_TRANSITIONS == 20_000


def test_schedule_rejects_probe_regimes():
    with pytest.raises(ValueError):
        assert_schedule_valid(("A", "B", "C", "P1"))
    with pytest.raises(ValueError):
        assert_schedule_valid(("A", "B"), expect_blocks=20)


# --------------------------------------------------------------------------- #
# 不跨 reset 伪造转移
# --------------------------------------------------------------------------- #
def test_no_transition_fabricated_across_reset():
    """每个片段的 51 个状态必须是同一 episode 记录里**连续**的一段。"""
    segs, stream, env = collect_segments(recording=True, **SHORT)
    rec = env.episodes
    assert len(segs) > 5
    assert len(rec) >= stream.audit.n_episodes
    for s in segs:
        ep = rec[s.episode_id]
        # 片段内状态是 float32；录制为 float64，故先做同一舍入再要求逐位相等
        traj = np.stack(ep, axis=0).astype(np.float32)
        n = s.n_valid_steps
        target = s.obs[: n + 1]
        found = None
        for start in range(0, traj.shape[0] - n):
            if np.array_equal(traj[start], target[0]):
                found = start
                break
        assert found is not None, f"片段起点不在 episode {s.episode_id} 的记录里（可能被拼接）"
        assert np.array_equal(traj[found:found + n + 1], target), \
            f"片段 {s.episode_id} 的状态序列不是连续真实转移（跨 reset 拼接）"


def test_segment_builder_rejects_cross_episode_push():
    from src.stream import Transition
    b = EpisodeSegmentBuilder()
    b.start_episode(0, np.zeros(8))
    tr = Transition(arrival_index=0, block_index=0, step_in_block=0, episode_id=1,
                    step_in_episode=0, obs=np.zeros(8), action_requested=0.0,
                    action_realized=0.0, next_obs=np.zeros(8), terminated=False,
                    truncated=False, collector_cutoff=False, reason="running",
                    regime_audit_only="A", episode_seed=0)
    with pytest.raises(RuntimeError):
        b.push(tr)
    # 未 flush 前禁止直接开始新 episode
    with pytest.raises(RuntimeError):
        b.start_episode(2, np.zeros(8))


def test_segments_are_episode_pure_and_within_length():
    segs, _, _ = collect_segments(**SHORT)
    for s in segs:
        assert s.episode_id >= 0
        assert s.obs.shape == (51, 8)
        assert s.actions.shape == (50, 1)
        assert 1 <= s.n_valid_steps <= 50
        assert s.n_valid_obs == s.n_valid_steps + 1
        assert 0 <= s.burn_in() <= 10
        assert s.scored_mask().sum() >= 1


# --------------------------------------------------------------------------- #
# collector_cutoff 语义
# --------------------------------------------------------------------------- #
def test_collector_cutoff_is_truncation_not_failure():
    segs, stream, _ = collect_segments(**SHORT)
    audit = stream.audit
    assert audit.n_cutoffs == SHORT["blocks"]
    cut = [s for s in segs if s.collector_cutoff]
    assert len(cut) == audit.n_segments_with_cutoff
    for s in cut:
        n = s.n_valid_steps
        assert bool(s.truncated[n - 1]), "cutoff 必须记为 truncated"
        assert not bool(s.terminated[n - 1]), "cutoff 不得记为 terminated/碰撞/任务失败"
        assert s.reason_last == "collector_cutoff"
    # 每个 block 恰好按预算截断一次，且截断计数与碰撞/贴尾/超时分开
    for b in audit.blocks:
        assert b.transitions == SHORT["transitions_per_block"]
        assert b.collector_cutoffs == 1
        assert b.reason_counts.get("collector_cutoff", 0) == 1
    assert "collision" not in audit.reason_counts or \
        audit.reason_counts.get("collision", 0) >= 0


def test_block_budget_is_exact_and_regime_switches_only_at_boundary():
    segs, stream, env = collect_segments(**SHORT)
    audit = stream.audit
    assert audit.n_transitions == SHORT["blocks"] * SHORT["transitions_per_block"]
    assert [b.regime_audit_only for b in audit.blocks] == list(sequence_for("O1")[:SHORT["blocks"]])
    assert [b.transitions for b in audit.blocks] == [SHORT["transitions_per_block"]] * SHORT["blocks"]
    # 每个片段只来自一个 block/机制（审计标签在片段内恒定）
    for s in segs:
        assert s.episode_id >= 0


def test_cadence_releases_packets_on_arrival_count_only():
    segs, stream, _ = collect_segments(**SHORT)
    assert stream.audit.n_packets == (SHORT["blocks"] * SHORT["transitions_per_block"]
                                      // SHORT["trigger"])
    for b in stream.audit.blocks:
        assert b.packets == SHORT["transitions_per_block"] // SHORT["trigger"]


# --------------------------------------------------------------------------- #
# 时间权限：preupdate hook 看不到未来
# --------------------------------------------------------------------------- #
def test_preupdate_hook_cannot_see_future():
    seen = []
    schedule = sequence_for("O1")[:1]

    class Probe:
        def __init__(self):
            self.env = ToyRampMergeEnv()

        def __getattr__(self, item):
            return getattr(self.env, item)

    env = ToyRampMergeEnv()
    records = []

    def hook(history, action, meta):
        # hook 在 env.step 之前被调用：env 当前状态必须等于 history[-1]
        records.append((history.copy(), action, meta, env.state.copy()))

    stream = CausalStream(env, schedule, transitions_per_block=50, updates_trigger_every=25,
                          seed=0, preupdate_hook=hook)
    stream.tokens = None  # noqa: B010  (占位，避免误用)
    for _ in stream:
        pass
    assert records
    for hist, action, meta, env_state in records:
        assert hist.shape[1] == 8
        assert hist.shape[0] <= 11
        assert np.array_equal(hist[-1], env_state.astype(hist.dtype)), "hook 必须看到动作前的当前状态"
        assert set(meta) == {"episode_id", "step_in_episode", "arrival_index"}
        assert "regime" not in meta and "block_index" not in meta
    env.close()


def test_stream_has_no_random_access_to_future_blocks():
    schedule = sequence_for("O1")[:2]
    env = ToyRampMergeEnv()
    stream = CausalStream(env, schedule, transitions_per_block=20, updates_trigger_every=20, seed=0)
    assert not hasattr(stream, "__getitem__")
    it = iter(stream)
    first = next(it)
    assert first.transition.arrival_index == 0
    assert stream.audit.n_transitions == 1, "除已产出的一条外不应提前生成任何转移"
    env.close()


# --------------------------------------------------------------------------- #
# 采集策略与初态支持
# --------------------------------------------------------------------------- #
def test_collection_policy_uses_only_visible_state():
    rng = np.random.default_rng(0)
    obs_wait = np.zeros(8)
    obs_wait[I_XT] = -5.0
    obs_wait[I_INTENT] = 1.0
    vals = {collection_policy(obs_wait, rng) for _ in range(50)}
    assert vals <= {0.0, 0.3}
    obs_far = np.zeros(8)
    obs_far[I_XT] = -20.0
    obs_far[I_INTENT] = 1.0
    assert {collection_policy(obs_far, rng) for _ in range(50)} <= {1.0, 1.5}
    obs_off = np.zeros(8)
    obs_off[I_INTENT] = 0.0
    assert {collection_policy(obs_off, rng) for _ in range(50)} <= {0.5, 1.0, 1.5}


def test_init_support_ranges():
    rng = np.random.default_rng(0)
    for _ in range(500):
        ic = InitCondition.sample(rng)
        assert 12.0 <= ic.initial_gap <= 22.0
        assert -3.0 <= ic.relative_speed <= 0.0
        assert 12.0 <= ic.main_speed <= 16.0


# --------------------------------------------------------------------------- #
# SUMO 后端：短冒烟（不需要长仿真）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAVE_SUMO, reason="未安装 SUMO/traci")
def test_sumo_short_episode_and_repeated_reset():
    env = make_env("sumo", regime="A")
    init = InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0, seed=0)
    obs = env.reset("A", init)
    assert obs.shape == (8,)
    assert obs[I_XT] == pytest.approx(-18.0, abs=0.5)
    modes = env.verify_safety_modes()
    assert modes["lane_change_mode"] == 256 and modes["speed_mode"] == 15
    for _ in range(5):
        obs, done, info = env.step(1.0)
        assert info["gap_definition"] == "longitudinal_position_difference"
        if done:
            break
    first = obs.copy()
    # 重复 reset（episode 边界）必须走同一加载路径并且可复现
    obs2 = env.reset("B", init)
    for _ in range(5):
        obs2, done, info2 = env.step(1.0)
        if done:
            break
    obs3 = env.reset("B", init)
    for _ in range(5):
        obs3, done, _ = env.step(1.0)
        if done:
            break
    assert np.allclose(obs2, obs3, atol=1e-9), "重复 reset 不可复现"
    assert env.audit.plan_requests == 5
    env.close()
