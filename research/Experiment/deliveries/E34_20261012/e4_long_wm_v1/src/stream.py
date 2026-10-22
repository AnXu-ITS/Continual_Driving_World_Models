"""E4 因果流生成器：20 block × 20,000 转移，块边界 `collector_cutoff`。

协议 §3、§4（E4-LONG-WM-DESIGN-v1.0）
------------------------------------
- 每块目标 20,000 个**真实执行**转移，共 400,000/链；到第 20,000 步把当时仍在进行的
  episode 记为 `collector_cutoff`（采集截断，**不是**碰撞/贴尾/timeout/环境 terminal），
  保存真实最后一个 `next_obs` 与原因，然后 reset 并切换机制。
- 绝不跨 reset 拼接状态：片段只能来自同一 episode；本模块的
  :class:`EpisodeSegmentBuilder` 在 episode 边界强制 flush，收到不同 `episode_id` 的转移会直接报错。
- 片段最多 50 个转移 / 51 个状态，前 10 步可作 burn-in；不足长度保留为 padding + mask；
  短段 burn-in = `min(10, L-1)`，保证至少 1 个有效转移。
- 更新节奏：每到达 1,000 个转移释放一次当前包并运行 25 次优化更新（每块 500、每链 10,000）。
  触发只看到达计数，**不读**真实 block 边界。
- 采集策略只依赖当前可见状态（镜像参考 `toy_env.collection_policy`），不读真实机制 ID、
  不依赖被比较的 WM。机制标签、block ID 只进入本模块与评价器的审计记录。

时间权限的可测试表面
--------------------
:class:`CausalStream` 支持 `preupdate_hook(history, action, meta)`，在 `env.step` **之前**调用，
只传入当前可见历史与请求动作；hook 拿不到 `next_obs`，也拿不到机制/block 标签。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import regimes
from .replay import (HISTORY_STEPS, OBS_DIM, SEG_STATES, SEG_TRANSITIONS, Segment)
from .sumo_env import I_INTENT, I_XT, InitCondition, TAILGATE_M, BaseRegimeEnv, make_env

# --------------------------------------------------------------------------- #
# 主序列（协议 §3.1）：每条 20 块，每 4 块末端回到 A
# --------------------------------------------------------------------------- #
O1_SEQUENCE: Tuple[str, ...] = (
    "B", "C", "D", "A", "B", "D", "C", "A", "C", "B", "D", "A", "C", "D", "B", "A", "D", "B", "C", "A",
)
O2_SEQUENCE: Tuple[str, ...] = (
    "D", "C", "B", "A", "C", "D", "B", "A", "D", "B", "C", "A", "B", "D", "C", "A", "C", "B", "D", "A",
)
STATIONARY_SEQUENCE: Tuple[str, ...] = ("A",) * 20     # §3.4 平稳控制
PRETRAIN_SEQUENCE: Tuple[str, ...] = ("A",)           # §3.1 共同 M0

BLOCKS: int = 20
TRANSITIONS_PER_BLOCK: int = 20_000
TOTAL_TRANSITIONS_PER_CHAIN: int = BLOCKS * TRANSITIONS_PER_BLOCK      # 400,000
UPDATES_TRIGGER_EVERY: int = 1_000
UPDATES_PER_TRIGGER: int = 25
UPDATES_PER_BLOCK: int = (TRANSITIONS_PER_BLOCK // UPDATES_TRIGGER_EVERY) * UPDATES_PER_TRIGGER  # 500
UPDATES_PER_CHAIN: int = BLOCKS * UPDATES_PER_BLOCK                    # 10,000
PRETRAIN_TRANSITIONS: int = 20_000
PRETRAIN_UPDATES: int = 2_000

#: Stationary control (protocol section 3.4).  ``A20`` repeats one fixed
#: mechanism for all 20 blocks, so a comparison against the non-stationary
#: orders isolates *continual non-stationarity* from *training age*: the two
#: arms see the same total data, the same update count and the same optimizer
#: protocol, and only the mechanism schedule differs.  It is a plasticity
#: diagnostic, never a fifth method.
STATIONARY_AGE20_SEQUENCE: Tuple[str, ...] = ("A",) * BLOCKS

SEQUENCES: Dict[str, Tuple[str, ...]] = {
    "O1": O1_SEQUENCE, "O2": O2_SEQUENCE, "A20": STATIONARY_SEQUENCE, "M0": PRETRAIN_SEQUENCE,
}


def sequence_for(order: str, max_blocks: Optional[int] = None) -> Tuple[str, ...]:
    """The regime schedule for one order, optionally truncated to ``max_blocks``.

    Truncation exists so a reduced-scale development chain can run the *same*
    code path as the protocol-scale chain.  A truncated schedule is reported
    with its own block count and must never be reported as an order result.
    """
    if order in SEQUENCES:
        schedule = SEQUENCES[order]
    elif order in ("A20", "stationary_age20"):
        schedule = STATIONARY_AGE20_SEQUENCE
    else:
        raise KeyError(f"未知顺序 {order!r}；可用 {sorted(SEQUENCES)}")
    if max_blocks is not None:
        n = int(max_blocks)
        if n <= 0:
            raise ValueError("max_blocks must be positive")
        original = len(schedule)
        schedule = schedule[:n]
        if len(schedule) != n:
            raise ValueError(
                f"order {order!r} only defines {original} blocks; cannot truncate to {n}"
            )
    return tuple(schedule)


def assert_schedule_valid(schedule: Sequence[str], expect_blocks: Optional[int] = None,
                          require_balanced: bool = True) -> None:
    """Validate a regime schedule.

    ``require_balanced`` enforces the main-order rule that each of A-D appears
    exactly ``BLOCKS/4`` times.  The **stationary control is deliberately not
    balanced** - it repeats one fixed mechanism for every block, which is the whole
    point of the control - so callers must pass ``require_balanced=False`` for it.
    Silently relaxing the check for every schedule would have removed the guarantee
    that the main orders really are balanced.
    """
    if expect_blocks is not None and len(schedule) != expect_blocks:
        raise ValueError(f"schedule 长度必须是 {expect_blocks}，收到 {len(schedule)}")
    for r in schedule:
        if r not in regimes.MAIN_REGIME_IDS:
            raise ValueError(f"主流机制只能是 A–D，收到 {r!r}（探针机制永不进入主流）")
    if require_balanced and expect_blocks == BLOCKS:
        counts = {r: schedule.count(r) for r in regimes.MAIN_REGIME_IDS}
        if any(v != BLOCKS // len(regimes.MAIN_REGIME_IDS) for v in counts.values()):
            raise ValueError(f"每个机制应恰好出现 {BLOCKS // 4} 次，实际 {counts}")


# --------------------------------------------------------------------------- #
# 采集策略（镜像 reference toy_env.collection_policy；只读当前可见状态）
# --------------------------------------------------------------------------- #
def collection_policy(obs: np.ndarray, rng: np.random.Generator) -> float:
    """独立于学习型 WM 的采集策略：覆盖等待/缓行/并入。

    `obs[I_XT] = gap_trail = x_e - x_trail`（>0 表示自车在 trailing 前方）。
    """
    gap = float(obs[I_XT])
    intent = float(obs[I_INTENT])
    if intent > 0.5:
        if gap < -2.5 * TAILGATE_M:
            return float(rng.choice([1.0, 1.5]))
        return float(rng.choice([0.0, 0.3]))
    return float(rng.choice([0.5, 1.0, 1.5]))


# --------------------------------------------------------------------------- #
# 转移 / 包 / 审计
# --------------------------------------------------------------------------- #
@dataclass
class Transition:
    arrival_index: int            # 全局到达序号（0 基）
    block_index: int
    step_in_block: int
    episode_id: int
    step_in_episode: int
    obs: np.ndarray               # s_t (8,)
    action_requested: float
    action_realized: float
    next_obs: np.ndarray          # s_{t+1} (8,)，截断时也是真实 next_obs
    terminated: bool
    truncated: bool
    collector_cutoff: bool
    reason: str
    regime_audit_only: str
    episode_seed: int
    init: Dict[str, float] = field(default_factory=dict)

    def to_audit_dict(self) -> dict:
        return {
            "arrival_index": self.arrival_index, "block_index": self.block_index,
            "step_in_block": self.step_in_block, "episode_id": self.episode_id,
            "step_in_episode": self.step_in_episode,
            "action_requested": self.action_requested, "action_realized": self.action_realized,
            "terminated": self.terminated, "truncated": self.truncated,
            "collector_cutoff": self.collector_cutoff, "reason": self.reason,
            "regime_audit_only": self.regime_audit_only, "episode_seed": self.episode_seed,
        }


@dataclass
class Packet:
    """一个固定节奏窗口内释放的、已完成且只含过去数据的片段包。"""

    packet_index: int
    first_arrival_index: int
    last_arrival_index: int
    n_arrivals: int
    segments: List[Segment] = field(default_factory=list)
    block_indices: List[int] = field(default_factory=list)
    expired: bool = False
    is_final_partial: bool = False
    """True 表示这是流结束时的收尾包：片段数可能少于触发量，因为它承载的是
    末尾残留而非一个完整节奏窗口。它照常接纳一次，但不应被当作标准节奏窗口计数。"""

    def __len__(self) -> int:
        return len(self.segments)

    def expire(self) -> None:
        """更新结束后立即失效：当前包绝不成为无界历史。"""
        self.segments = []
        self.expired = True

    def _check_live(self) -> None:
        if self.expired:
            raise RuntimeError(
                f"packet {self.packet_index} 已过期：未进入有界记忆的旧包不允许再被读取")

    def admit_all(self, replay, tag: Optional[str] = None) -> int:
        """把包内每个片段**接纳一次**；返回首次接纳数。"""
        self._check_live()
        if replay is None:
            return 0
        n_first = 0
        for seg in self.segments:
            if replay.admit(seg, tag=tag):
                n_first += 1
        return n_first

    def draw_current(self, n: int, rng: np.random.Generator) -> Tuple[List[Segment], int]:
        """从当前包有放回取 n 段；不足时返回实际数量（0 表示需要回退）。"""
        self._check_live()
        if not self.segments:
            return [], int(n)
        idx = rng.integers(0, len(self.segments), size=int(n))
        return [self.segments[int(i)] for i in idx], 0


@dataclass
class Iteration:
    transition: Transition
    packet: Optional[Packet]


@dataclass
class BlockRecord:
    block_index: int
    regime_audit_only: str
    transitions: int = 0
    episodes_started: int = 0
    episodes_ended_naturally: int = 0
    collector_cutoffs: int = 0
    reason_counts: Dict[str, int] = field(default_factory=dict)
    segments_released: int = 0
    packets: int = 0


@dataclass
class StreamAudit:
    n_transitions: int = 0
    n_episodes: int = 0
    n_segments: int = 0
    n_packets: int = 0
    n_cutoffs: int = 0
    n_segments_with_cutoff: int = 0
    reason_counts: Dict[str, int] = field(default_factory=dict)
    blocks: List[BlockRecord] = field(default_factory=list)
    update_batches: int = 0
    max_episode_len_seen: int = 0
    min_episode_len_seen: int = 0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["blocks"] = [b.__dict__ for b in self.blocks]
        return d


# --------------------------------------------------------------------------- #
# 片段构造器（episode 安全）
# --------------------------------------------------------------------------- #
class EpisodeSegmentBuilder:
    """把一个 episode 的转移切成 ≤50 转移 / 51 状态的片段。

    关键不变式：**只能接收同一 episode 的转移**；episode 结束时必须 `flush()`。
    违反者立刻抛错，因此不可能在 reset 之间伪造转移。
    """

    def __init__(self, max_transitions: int = SEG_TRANSITIONS):
        if max_transitions != SEG_TRANSITIONS:
            raise ValueError("E4 固定 50 转移/片段（协议 §4.3）")
        self.max_transitions = int(max_transitions)
        self.episode_id: Optional[int] = None
        self._obs: List[np.ndarray] = []          # 状态缓冲（len = steps+1）
        self._act: List[float] = []
        self._term: List[bool] = []
        self._trunc: List[bool] = []
        self._reasons: List[str] = []
        self._first_arrival: int = -1
        self._last_seg_ref: Optional[Segment] = None   # 含最近一条转移的片段（用于 cutoff 标记）
        self.last_cutoff_segment: Optional[Segment] = None
        self._saw_cutoff: bool = False                 # 本段缓冲中是否出现截断转移
        self._closed = True

    # ---- 生命周期 ----
    def start_episode(self, episode_id: int, first_obs: np.ndarray) -> None:
        if not self._closed:
            raise RuntimeError("上一个 episode 未 flush，禁止开始新 episode（防跨 reset 拼接）")
        self.episode_id = int(episode_id)
        self._obs = [np.asarray(first_obs, dtype=np.float32).copy()]
        self._act, self._term, self._trunc, self._reasons = [], [], [], []
        self._first_arrival = -1
        self._last_seg_ref = None
        self.last_cutoff_segment = None
        self._saw_cutoff = False
        self._closed = False

    def push(self, tr: Transition) -> Optional[Segment]:
        if self._closed:
            raise RuntimeError("episode 已关闭：必须先 start_episode")
        if int(tr.episode_id) != self.episode_id:
            raise RuntimeError(
                f"拒绝跨 episode 拼接：builder episode={self.episode_id}，收到 {tr.episode_id}")
        if self._first_arrival < 0:
            self._first_arrival = int(tr.arrival_index)
        self._act.append(float(tr.action_requested))
        self._term.append(bool(tr.terminated))
        self._trunc.append(bool(tr.truncated) or bool(tr.collector_cutoff))
        self._reasons.append(str(tr.reason))
        if tr.collector_cutoff:
            # 记录截断来源，使片段本身携带 collector_cutoff 标志；否则该标志会丢失，
            # 只能从 truncated[50] 间接推断，且 flush() 的显式 cutoff 参数才会补记。
            self._saw_cutoff = True
        self._obs.append(np.asarray(tr.next_obs, dtype=np.float32).copy())
        if len(self._act) == self.max_transitions:
            return self._emit_full()
        return None

    def has_buffered_transitions(self) -> bool:
        """本 episode 是否仍有未发射的转移。"""
        return bool(self._act)

    def buffer_holds_last_segment(self) -> bool:
        """缓冲为空，且已有片段被发射过（截断步可能落在已发射的那一段）。"""
        return (not self._act) and self._last_seg_ref is not None and not self._closed

    def reopen_tail_for(self, tr: "Transition", first_obs: np.ndarray) -> None:
        """为一条尚未进入任何片段的转移重开尾段（截断步落在已发射片段之后的边界情形）。

        只负责开启并推入；**不发射**，由调用方统一 `flush()`，避免同一步重复发射。
        """
        if self._closed or self._act:
            raise RuntimeError("reopen_tail_for 仅用于缓冲为空且 episode 未关闭的情形")
        self.start_episode(tr.episode_id, first_obs)
        emitted = self.push(tr)
        if emitted is not None:
            # 单条转移不可能填满 50 步，因此这里不应发生
            raise RuntimeError("reopen_tail_for 意外发射了片段")

    def flush(self, cutoff: bool = False) -> Optional[Segment]:
        """episode 结束（自然终止 / 截断 / block 预算 cutoff）时关闭尾段。

        截断标志只应落在**包含截断步的片段**上。三种情形：
          1. 截断步落在尾段中（`_act` 非空）→ 尾段即目标，`_saw_cutoff` 已置位；
          2. 截断步恰好填满一个片段并被立即发射（`_act` 为空）→ 那个满段即目标，
             由 `push()` 的 `_saw_cutoff` 置位；
          3. 截断步是一个新片段的**第一条**转移 —— 此时必须新建尾段承载它，
             否则该截断步不会进入任何片段，导致审计计数与片段标志不一致。
        """
        if self._closed:
            return None
        seg = None
        if self._act:
            seg = self._emit_tail()
        self.last_cutoff_segment = None
        if cutoff:
            # 截断步始终落在尾段里：要么尾段非空（seg），要么本步刚发射的满段已通过
            # _saw_cutoff 置位（此时尾段为空，标志已在那个满段上）。不再改标 _last_seg_ref，
            # 否则会把一个不含截断步的正常满段误标为截断。
            if seg is not None:
                seg.collector_cutoff = True
                self.last_cutoff_segment = seg
            elif self._last_seg_ref is not None and self._last_seg_ref.collector_cutoff:
                self.last_cutoff_segment = self._last_seg_ref
        self._closed = True
        self._obs, self._act, self._term, self._trunc, self._reasons = [], [], [], [], []
        self._saw_cutoff = False
        return seg

    # ---- 发射 ----
    def _emit_full(self) -> Segment:
        seg = self._build(self.max_transitions)
        self._obs = [self._obs[-1]]
        self._act, self._term, self._trunc, self._reasons = [], [], [], []
        self._first_arrival = -1
        self._last_seg_ref = seg
        self._saw_cutoff = False
        return seg

    def _emit_tail(self) -> Segment:
        seg = self._build(len(self._act))
        self._last_seg_ref = seg
        return seg

    def _build(self, length: int) -> Segment:
        obs = np.zeros((SEG_STATES, OBS_DIM), dtype=np.float32)
        actions = np.zeros((SEG_TRANSITIONS, 1), dtype=np.float32)
        valid_obs = np.zeros((SEG_STATES,), dtype=np.bool_)
        valid_step = np.zeros((SEG_TRANSITIONS,), dtype=np.bool_)
        terminated = np.zeros((SEG_TRANSITIONS,), dtype=np.bool_)
        truncated = np.zeros((SEG_TRANSITIONS,), dtype=np.bool_)

        n = int(length)
        obs[: n + 1] = np.stack(self._obs[: n + 1], axis=0)
        actions[:n, 0] = np.asarray(self._act[:n], dtype=np.float32)
        valid_obs[: n + 1] = True
        valid_step[:n] = True
        terminated[:n] = np.asarray(self._term[:n], dtype=np.bool_)
        truncated[:n] = np.asarray(self._trunc[:n], dtype=np.bool_)
        return Segment(obs=obs, actions=actions, valid_obs=valid_obs, valid_step=valid_step,
                       terminated=terminated, truncated=truncated,
                       episode_id=int(self.episode_id), first_arrival_index=int(self._first_arrival),
                       collector_cutoff=bool(self._saw_cutoff), reason_last=str(self._reasons[n - 1]))


# --------------------------------------------------------------------------- #
# 因果流
# --------------------------------------------------------------------------- #
class CausalStream:
    """按 block 顺序生成 episode 记录；训练侧只能通过它按时间顺序看到数据。"""

    def __init__(
        self,
        env: BaseRegimeEnv,
        schedule: Sequence[str],
        transitions_per_block: int = TRANSITIONS_PER_BLOCK,
        updates_trigger_every: int = UPDATES_TRIGGER_EVERY,
        seed: int = 0,
        collector: Callable[[np.ndarray, np.random.Generator], float] = collection_policy,
        init_sampler: Optional[Callable[[np.random.Generator], InitCondition]] = None,
        preupdate_hook: Optional[Callable[[np.ndarray, float, dict], None]] = None,
        history_states: int = HISTORY_STEPS + 1,
        strict_budget: bool = True,
        expect_blocks: Optional[int] = None,
        require_balanced: Optional[bool] = None,
    ):
        """``expect_blocks`` asserts the schedule length.

        A protocol-scale chain asserts 20; a reduced development chain asserts
        its own (smaller) block count explicitly, so a truncated schedule can
        never be mistaken for a full order.  Callers obtain a truncated
        schedule from :func:`sequence_for` with ``max_blocks``.

        ``require_balanced`` defaults to ``True`` for the balanced main orders and
        to ``False`` for the stationary ``A20`` control, which repeats one
        mechanism by design.
        """
        if require_balanced is None:
            require_balanced = len(set(schedule)) > 1
        assert_schedule_valid(schedule, expect_blocks=expect_blocks,
                              require_balanced=require_balanced)
        self.env = env
        self.schedule = tuple(schedule)
        self.transitions_per_block = int(transitions_per_block)
        self.updates_trigger_every = int(updates_trigger_every)
        self.seed = int(seed)
        self.collector = collector
        self.init_sampler = init_sampler or (lambda rng: InitCondition.sample(rng))
        self.preupdate_hook = preupdate_hook
        self.history_states = int(history_states)
        self.strict_budget = bool(strict_budget)

        # 随机流分离：环境初态 / 采集器 / （未来）其它用途互不共用
        self.env_rng = np.random.default_rng(self.seed * 2 + 1)
        self.collector_rng = np.random.default_rng(self.seed * 2 + 2)

        self.audit = StreamAudit()
        self.arrival_index = 0
        self.episode_id = -1
        self.block_index = -1
        self.regime = self.schedule[0]
        self.current_obs: Optional[np.ndarray] = None
        self.episode_seed = 0
        self.current_init: Optional[InitCondition] = None
        self._history: List[np.ndarray] = []
        self._builder = EpisodeSegmentBuilder()
        self._pending_segments: List[Segment] = []
        self._block_buffer: List[Segment] = []
        self._packet_index = 0
        self._arrivals_since_packet = 0
        self._first_arrival_of_packet = 0
        self._packet_blocks: List[int] = []
        self._step_in_block = 0
        self._step_in_episode = 0
        self._started = False

    # ---- 统计口径 ----
    @property
    def n_blocks(self) -> int:
        return len(self.schedule)

    @property
    def total_transitions(self) -> int:
        return self.n_blocks * self.transitions_per_block

    @property
    def total_updates(self) -> int:
        return (self.total_transitions // self.updates_trigger_every) * UPDATES_PER_TRIGGER

    # ---- 主循环 ----
    def _reset_episode(self, block_index: int, regime: str) -> None:
        self._builder.flush()                       # 防御：上一个 episode 必须已关闭
        init = self.init_sampler(self.env_rng)
        obs = self.env.reset(regime, init)
        self.episode_id += 1
        self.episode_seed = int(init.seed)
        self.current_init = init
        self.current_obs = np.asarray(obs, dtype=np.float64)
        self._step_in_episode = 0
        self._history = [self.current_obs.astype(np.float32).copy()]
        self._builder.start_episode(self.episode_id, self.current_obs)
        self.audit.n_episodes += 1
        self.audit.blocks[block_index].episodes_started += 1

    def _start_block(self, block_index: int, regime: str) -> None:
        self.block_index = block_index
        self.regime = regime
        self._step_in_block = 0
        self.audit.blocks.append(BlockRecord(block_index=block_index, regime_audit_only=regime))
        self._reset_episode(block_index, regime)

    def __iter__(self) -> Iterator[Iteration]:
        if self._started:
            raise RuntimeError("CausalStream 只能被消费一次（因果迭代器）")
        self._started = True
        for block_index, regime in enumerate(self.schedule):
            self._start_block(block_index, regime)
            while self._step_in_block < self.transitions_per_block:
                yield self._advance()
            if self.strict_budget and self._step_in_block != self.transitions_per_block:
                raise AssertionError("block 转移数不等于预算")
        # 流结束时必须把仍留在缓冲里的片段交付出去。块预算不是触发间隔整数倍时
        # （例如 block=120、trigger=50），末尾会剩下一个不足触发量的缓冲；若不冲刷，
        # 这些已发射片段永远到不了任何 packet，形成静默的数据丢失。
        final = self._flush_final_packet()
        if final is not None:
            yield Iteration(transition=None, packet=final)

    def _flush_final_packet(self) -> Optional[Packet]:
        """把末尾残留片段作为最后一个 packet 交付（不足触发量也照发）。"""
        if not self._block_buffer:
            return None
        pkt = Packet(
            packet_index=self._packet_index,
            first_arrival_index=self._first_arrival_of_packet,
            last_arrival_index=self.arrival_index - 1,
            n_arrivals=self._arrivals_since_packet,
            segments=list(self._block_buffer),
            block_indices=sorted(set(self._packet_blocks)),
            is_final_partial=True,
        )
        self._block_buffer = []
        self._packet_index += 1
        self._arrivals_since_packet = 0
        self._first_arrival_of_packet = self.arrival_index
        self._packet_blocks = []
        self.audit.n_packets += 1
        return pkt

    def _advance(self) -> Iteration:
        obs = self.current_obs
        assert obs is not None
        action = float(self.collector(obs, self.collector_rng))

        if self.preupdate_hook is not None:
            hist = np.stack(self._history[-self.history_states:], axis=0)
            self.preupdate_hook(hist, action,
                                {"episode_id": self.episode_id,
                                 "step_in_episode": self._step_in_episode,
                                 "arrival_index": self.arrival_index})

        next_obs, done, info = self.env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float64)

        last_of_block = (self._step_in_block + 1) == self.transitions_per_block
        cutoff = bool(last_of_block and not done)   # 只截断"当时仍在进行"的 episode
        terminated = bool(info.get("terminated", False))
        truncated = bool(info.get("truncated", False)) or cutoff
        reason = str(info.get("reason", "running"))
        if cutoff:
            reason = "collector_cutoff"
            # 截断不是碰撞、不是贴尾、不是 timeout、不是异常移除：
            terminated = False

        tr = Transition(
            arrival_index=self.arrival_index, block_index=self.block_index,
            step_in_block=self._step_in_block, episode_id=self.episode_id,
            step_in_episode=self._step_in_episode, obs=obs.copy(),
            action_requested=action, action_realized=float(info.get("action_actual", action)),
            next_obs=next_obs.copy(), terminated=terminated, truncated=truncated,
            collector_cutoff=cutoff, reason=reason, regime_audit_only=self.regime,
            episode_seed=self.episode_seed,
            init=self.current_init.to_dict() if self.current_init else {},
        )

        seg = self._builder.push(tr)
        if seg is not None:
            self._release_segment(seg)
        if not self._packet_blocks or self._packet_blocks[-1] != self.block_index:
            self._packet_blocks.append(self.block_index)

        br = self.audit.blocks[self.block_index]
        br.transitions += 1
        br.reason_counts[reason] = br.reason_counts.get(reason, 0) + 1
        self.audit.n_transitions += 1
        self.audit.reason_counts[reason] = self.audit.reason_counts.get(reason, 0) + 1
        if cutoff:
            self.audit.n_cutoffs += 1
            br.collector_cutoffs += 1

        # episode 生命周期
        if cutoff or done:
            tail = self._builder.flush(cutoff=cutoff)
            if tail is not None:
                self._release_segment(tail)
            if cutoff and self._builder.last_cutoff_segment is not None:
                self.audit.n_segments_with_cutoff += 1
            self.audit.max_episode_len_seen = max(self.audit.max_episode_len_seen, self._step_in_episode + 1)
            if self.audit.min_episode_len_seen == 0:
                self.audit.min_episode_len_seen = self._step_in_episode + 1
            else:
                self.audit.min_episode_len_seen = min(self.audit.min_episode_len_seen, self._step_in_episode + 1)
            if not cutoff and done:
                br.episodes_ended_naturally += 1

        # 推进计数器
        self._history.append(next_obs.astype(np.float32).copy())
        if len(self._history) > self.history_states:
            self._history = self._history[-self.history_states:]
        self.current_obs = next_obs
        self._step_in_episode += 1
        self._step_in_block += 1
        self.arrival_index += 1
        self._arrivals_since_packet += 1

        # episode 结束后（含 cutoff）立刻开始下一个（同一 block 内换新 episode）
        if (cutoff or done) and self._step_in_block < self.transitions_per_block:
            self._reset_episode(self.block_index, self.regime)

        packet = self._maybe_release_packet()
        return Iteration(transition=tr, packet=packet)

    def _release_segment(self, seg: Segment) -> None:
        self._block_buffer.append(seg)
        self.audit.n_segments += 1
        self.audit.blocks[self.block_index].segments_released += 1

    def _maybe_release_packet(self) -> Optional[Packet]:
        if self._arrivals_since_packet < self.updates_trigger_every:
            return None
        # 触发只看到达计数，不读 block 切换标志
        pkt = Packet(
            packet_index=self._packet_index,
            first_arrival_index=self._first_arrival_of_packet,
            last_arrival_index=self.arrival_index - 1,
            n_arrivals=self._arrivals_since_packet,
            segments=list(self._block_buffer),
            block_indices=sorted(set(self._packet_blocks)),
        )
        self._block_buffer = []
        self._packet_index += 1
        self._arrivals_since_packet = 0
        self._first_arrival_of_packet = self.arrival_index
        self._packet_blocks = []
        self.audit.n_packets += 1
        self.audit.blocks[self.block_index].packets += 1
        return pkt

    # ---- 恢复支持 ----
    def state_dict(self) -> dict:
        return {
            "arrival_index": self.arrival_index, "episode_id": self.episode_id,
            "block_index": self.block_index, "step_in_block": self._step_in_block,
            "step_in_episode": self._step_in_episode,
            "arrivals_since_packet": self._arrivals_since_packet,
            "packet_index": self._packet_index,
            "env_rng": self.env_rng.bit_generator.state,
            "collector_rng": self.collector_rng.bit_generator.state,
        }


def build_stream(order: str = "O1", backend: str = "sumo", seed: int = 0,
                 transitions_per_block: int = TRANSITIONS_PER_BLOCK,
                 preupdate_hook=None, max_blocks: Optional[int] = None, **env_kwargs) -> CausalStream:
    """构造标准因果流（默认 20×20,000）。"""
    schedule = sequence_for(order, max_blocks=max_blocks)
    env = make_env(backend, regime=schedule[0], **env_kwargs)
    return CausalStream(env, schedule, transitions_per_block=transitions_per_block,
                        seed=seed, preupdate_hook=preupdate_hook,
                        expect_blocks=len(schedule))


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="E4 因果流自检（短规模）")
    ap.add_argument("--order", default="O1")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--transitions-per-block", type=int, default=60)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sched = sequence_for(args.order)[: args.blocks]
    env = make_env(args.backend, regime=sched[0])
    st = CausalStream(env, sched, transitions_per_block=args.transitions_per_block,
                      updates_trigger_every=20, seed=args.seed)
    for it in st:
        if it.packet is not None:
            print(f"packet {it.packet.packet_index}: segs={len(it.packet)} "
                  f"blocks={it.packet.block_indices} arrivals={it.packet.n_arrivals}")
            it.packet.expire()
    import json
    print(json.dumps(st.audit.to_dict(), ensure_ascii=False, indent=2))
    env.close()
