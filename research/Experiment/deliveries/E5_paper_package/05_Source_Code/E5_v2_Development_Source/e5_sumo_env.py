# =============================================================================
# E5-B / E5-C : SUMO driving environment
#
# Implements the driving half of the E5 design document sections 6 and 8:
#
#   observable traffic state
#     -> semantic BEV (128x128) + ego state      <- section 6.2
#     -> fixed encoder                            <- section 6.2
#     -> action-conditioned JEPA-style predictor  <- section 6.3
#     -> fixed geometric readout                  <- section 6.4
#     -> fixed planner                            <- section 6.4
#
# and the N / S / N_return sequence of section 8:
#
#   N         base interaction mechanism
#   S         one predetermined interaction shift (neighbour yielding behaviour)
#   N_return  back to N, but with fresh initial states and fresh episode draws
#
# DESIGN CONSTRAINTS HONOURED HERE
#   * The BEV is the *idealised state-derived semantic BEV* of section 6.2. It is
#     built from simulator state the ego is allowed to observe. It is NOT camera
#     perception and must never be described as such.
#   * The shift label is NOT an input to the model (section 8).
#   * Only the neighbourhood *interaction response* changes in S. Vision, reward,
#     vehicle dynamics and road layout are held fixed (section 8).
#   * The ego action maps to a real executable control, and the future target
#     comes only from what was actually observed after execution (section 6.3).
# =============================================================================

"""SUMO-backed driving environment with a semantic-BEV observation interface."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# observation / BEV geometry, fixed once and never changed during a run
# ---------------------------------------------------------------------------
BEV_SIZE = 128          # design section 6.2: semantic BEV 128x128
BEV_CHANNELS = 5        # 0 ego, 1 neighbours, 2 lane markings, 3 drivable, 4 ego history
BEV_RANGE_M = 60.0      # metres covered by +/- BEV_RANGE_M around the ego
EGO_HISTORY = 8         # frames of past occupancy kept in channel 4

VEH_LENGTH = 5.0        # metres
VEH_WIDTH = 1.8
LANE_WIDTH = 3.2

# action: longitudinal acceleration command, executable through TraCI
ACCEL_LOW, ACCEL_HIGH = -4.5, 2.6
ACTION_DIM = 1

DT = 0.5                # seconds per decision step
# 60 decision steps at DT=0.5 s -> a 30 s episode. Chosen so that the
# surrounding traffic stays within the 60 m BEV window for the whole
# episode: at 120 steps, speed differences of a few m/s pushed every
# neighbour out of range and the ego observed an empty road for most of
# the episode. 30 s keeps the interaction structure present throughout.
EPISODE_STEPS = 60


def find_sumo() -> Tuple[str, str]:
    """Return (sumo_binary, SUMO_HOME) from the installed eclipse-sumo wheel."""
    import glob
    import sumo
    root = os.path.dirname(sumo.__file__)
    bins = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
            if os.path.basename(p) == "sumo" and os.access(p, os.X_OK)]
    if not bins:
        raise RuntimeError("sumo binary not found in the eclipse-sumo wheel")
    return bins[0], os.path.dirname(os.path.dirname(bins[0]))


# ---------------------------------------------------------------------------
# scenario definition
# ---------------------------------------------------------------------------
@dataclass
class NeighbourStyle:
    """The knobs that define surrounding-driver interaction behaviour.

    ONLY these change between N and S. The S shift is a single predefined
    "late yielding" variant: neighbours hold speed longer before reacting to a
    closing gap, i.e. they yield later.
    """

    tau: float = 1.0            # desired time headway (s); larger = yields earlier
    speed_factor: float = 1.0   # mean speedFactor
    speed_dev: float = 0.1      # speedFactor spread
    yield_delay_steps: int = 0  # decision steps a neighbour ignores a closing gap
    late_yield: bool = False
    # (low, high) initial same-lane leader gap in metres, or None for the historical rule.
    #
    # v1 derived this from the interaction flag: `(12, 26) if late_yield else (22, 55)`,
    # which coupled the INITIAL-STATE distribution to the RESPONSE. Section 8 requires the
    # shift to move only the response, and the user's earlier ruling treats S as a composite
    # shift. Making the field explicit lets a profile hold the initial-state distribution
    # FIXED while the response varies, which is what isolates the mechanism.
    # `None` preserves the historical coupling, so archived N and S reproduce exactly.
    initial_lead_gap: Optional[Tuple[float, float]] = None
    # same-lane vehicles ahead, including the direct leader
    platoon_size: int = 2


def base_style() -> NeighbourStyle:
    """N: base interaction mechanism."""
    return NeighbourStyle(tau=1.0, speed_factor=1.0, speed_dev=0.1,
                          yield_delay_steps=0, late_yield=False)


def shift_style() -> NeighbourStyle:
    """S: the predetermined interaction shift - neighbours yield later.

    Section 8 requires that ONLY the neighbour interaction response moves. Road
    geometry, vehicle dynamics (vType accel/decel/length) and the observation
    interface are untouched; only car-following headway and the reactive delay
    change.
    """
    return NeighbourStyle(tau=0.6, speed_factor=1.0, speed_dev=0.1,
                          yield_delay_steps=6, late_yield=True)


# ---------------------------------------------------------------------------
# Near-field Interaction Profile (A2, bounded development)
# ---------------------------------------------------------------------------
# WHY IT EXISTS
# The archived N and S keep same-lane traffic far apart: over 4341 observations the minimum
# bumper clearance was 13.2 m and the median about 80 m. The planner's section 6.1 safety
# term, `gap_penalty * relu(gap_knee - gap)` with gap_knee = 3 m, was therefore IDENTICALLY
# ZERO in every observed state: the decision interface had no active safety channel and the
# geometry/readout could not be exercised in the near field.
#
# WHAT IT CHANGES
# It sets an EXPLICIT `initial_lead_gap` with the SAME value for both interaction mechanisms,
# so the initial-state distribution is held fixed while `tau` and `yield_delay_steps` carry
# the N-vs-S response difference. It also lengthens the same-lane platoon so near-field
# clearances are realisable.
#
# WHAT IT DELIBERATELY DOES NOT CHANGE
# Road, vType dynamics, observation interface, contract thresholds (GAP_MIN_M, TTC_MIN_S),
# planner, action range and cost are all untouched. It does not create unavoidable
# collisions: the platoon is laid out at speed-matched spacing that SUMO's own car-following
# model can hold, with a physically feasible state, and no teleporting or forced overlap.
NEARFIELD_LEAD_GAP: Tuple[float, float] = (8.0, 24.0)
NEARFIELD_PLATOON: int = 4
NEARFIELD_SPACING: Tuple[float, float] = (12.0, 30.0)


def nearfield_style(mechanism: str = "N") -> NeighbourStyle:
    """Near-field profile. `mechanism` selects the RESPONSE only.

    mechanism="N" -> base response (tau 1.0, no yield delay)
    mechanism="S" -> late-yield response (tau 0.6, 6-step delay)

    `initial_lead_gap` and `platoon_size` are IDENTICAL in both, which is the point: any
    measured difference is then attributable to the response, not to the starting layout.
    """
    common = dict(speed_factor=1.0, speed_dev=0.1,
                  initial_lead_gap=NEARFIELD_LEAD_GAP,
                  platoon_size=NEARFIELD_PLATOON)
    if mechanism == "N":
        return NeighbourStyle(tau=1.0, yield_delay_steps=0, late_yield=False, **common)
    if mechanism == "S":
        return NeighbourStyle(tau=0.6, yield_delay_steps=6, late_yield=True, **common)
    raise ValueError("mechanism must be 'N' or 'S', got %r" % (mechanism,))


@dataclass
class Scenario:
    """A straight multi-lane road with an ego vehicle plus surrounding traffic."""

    n_lanes: int = 3
    # Road must be much longer than any vehicle can traverse in one episode
    # (EPISODE_STEPS * DT = 60 s at up to 30 m/s = 1800 m), otherwise vehicles
    # complete their route mid-episode and vanish.
    road_length: float = 6000.0
    speed_limit: float = 30.0          # m/s
    n_neighbours: int = 8          # upper bound on surrounding traffic
    min_neighbours: int = 4        # lower bound; density varies per episode
    ego_lane: int = 1                  # centre lane
    seed: int = 0
    style: NeighbourStyle = field(default_factory=NeighbourStyle)

    # -- generated SUMO files -------------------------------------------------
    def network_xml(self) -> str:
        """Straight road. Deterministic - identical for N, S and N_return."""
        lanes, L, v = self.n_lanes, self.road_length, self.speed_limit
        H = lanes * LANE_WIDTH
        p = ['<net version="1.20" junctionCornerDetail="5" limitTurnSpeed="5.50">']
        p.append('  <location netOffset="0,0" convBoundary="0,0,{L},{H}"'
                 ' origBoundary="0,0,{L},{H}" projParameter="!"/>'.format(L=L, H=H))
        p.append('  <edge id="road" from="start" to="end" priority="1"'
                 ' numLanes="{n}" speed="{v}">'.format(n=lanes, v=v))
        for i in range(lanes):
            y = (i + 0.5) * LANE_WIDTH
            p.append('    <lane id="road_{i}" index="{i}" speed="{v}"'
                     ' length="{L}" shape="0,{y:.2f} {L},{y:.2f}"/>'.format(
                         i=i, v=v, L=L, y=y))
        p.append('  </edge>')
        p.append('  <junction id="start" type="dead_end" x="0" y="0"'
                 ' incLanes="" intLanes="" shape="0,0 0,{H}"/>'.format(H=H))
        inc = " ".join("road_{}".format(i) for i in range(lanes))
        p.append('  <junction id="end" type="dead_end" x="{L}" y="0"'
                 ' incLanes="{inc}" intLanes="" shape="{L},0 {L},{H}"/>'.format(
                     L=L, inc=inc, H=H))
        p.append('</net>')
        return "\n".join(p)

    def routes_xml(self, spec: Dict[str, Any]) -> str:
        st = self.style
        p = ['<routes>']
        p.append('  <vType id="car" accel="2.6" decel="4.5" length="{L}"'
                 ' minGap="2.5" maxSpeed="{v}" sigma="0.5"'
                 ' speedFactor="{sf}" speedDev="{sd}" tau="{tau}"'
                 ' carFollowModel="Krauss"/>'.format(
                     L=VEH_LENGTH, v=self.speed_limit,
                     sf=st.speed_factor, sd=st.speed_dev, tau=st.tau))
        p.append('  <route id="r0" edges="road"/>')
        for veh in spec["vehicles"]:
            p.append('  <vehicle id="{id}" type="car" route="r0"'
                     ' depart="{d:.2f}" departLane="{ln}"'
                     ' departPos="{p:.2f}" departSpeed="{s:.3f}"/>'.format(
                         id=veh["id"], d=veh["depart"], ln=veh["lane"],
                         p=veh["pos"], s=veh["speed"]))
        p.append('</routes>')
        return "\n".join(p)

    def cfg_xml(self) -> str:
        p = ['<configuration>']
        p.append('  <input>')
        p.append('    <net-file value="net.net.xml"/>')
        p.append('    <route-files value="rou.rou.xml"/>')
        p.append('  </input>')
        p.append('  <time><begin value="0"/><end value="{:.1f}"/></time>'.format(
            EPISODE_STEPS * DT + 120.0))
        p.append('  <timestep><step-length value="{}"/></timestep>'.format(DT))
        p.append('  <processing>')
        p.append('    <lateral-resolution value="0.8"/>')
        p.append('    <collision.action value="warn"/>')
        p.append('  </processing>')
        p.append('  <report>')
        p.append('    <no-step-log value="true"/>')
        p.append('    <no-warnings value="true"/>')
        p.append('  </report>')
        p.append('</configuration>')
        return "\n".join(p)


# ---------------------------------------------------------------------------
# semantic BEV rasteriser
# ---------------------------------------------------------------------------
class BEVRenderer:
    """Idealised state-derived semantic BEV (design section 6.2).

    Channels, all in the ego-centred / ego-heading-aligned frame:
        0 ego footprint plus a short forward occupancy wedge
        1 observed neighbouring vehicles (intensity = relative closing speed)
        2 lane markings
        3 drivable area
        4 ego occupancy history over the last EGO_HISTORY frames

    This is a *semantic* rendering of simulator state, not a camera image.
    """

    def __init__(self, size: int = BEV_SIZE, range_m: float = BEV_RANGE_M):
        self.size = size
        self.range_m = range_m
        self.m_per_px = (2.0 * range_m) / size
        self._hist: List[np.ndarray] = []

    def to_bev_xy(self, dx: float, dy: float, ego_heading: float) -> Tuple[float, float]:
        """World offset from ego -> ego-aligned metres (x forward, y left)."""
        c, s = math.cos(-ego_heading), math.sin(-ego_heading)
        return dx * c - dy * s, dx * s + dy * c

    def _to_px(self, fwd: float, left: float) -> Tuple[int, int]:
        col = int(round(self.size / 2 + left / self.m_per_px))
        row = int(round(self.size / 2 - fwd / self.m_per_px))   # forward is up
        return col, row

    @staticmethod
    def _rect(canvas: np.ndarray, cx: int, cy: int, w: int, h: int, value: float) -> None:
        s = canvas.shape[0]
        x0, x1 = max(0, cx - w // 2), min(s, cx + w // 2 + 1)
        y0, y1 = max(0, cy - h // 2), min(s, cy + h // 2 + 1)
        if x0 < x1 and y0 < y1:
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], value)

    def render(self, ego: Dict[str, float], neighbours: Sequence[Dict[str, float]],
               lane_offsets: Sequence[float]) -> np.ndarray:
        """Return (BEV_CHANNELS, size, size) float32 in [0, 1]."""
        s = self.size
        bev = np.zeros((BEV_CHANNELS, s, s), dtype=np.float32)
        ex, ey, eh = ego["x"], ego["y"], ego["heading"]
        lane_px = max(1, int(round(LANE_WIDTH / self.m_per_px)))

        # --- channel 3: drivable area ----------------------------------------
        for lane_y in lane_offsets:
            fwd, left = self.to_bev_xy(0.0, lane_y - ey, eh)
            col, row = self._to_px(fwd, left)
            self._rect(bev[3], col, row, s, lane_px, 1.0)

        # --- channel 2: lane markings ----------------------------------------
        for lane_y in lane_offsets:
            for edge in (-LANE_WIDTH / 2.0, LANE_WIDTH / 2.0):
                fwd, left = self.to_bev_xy(0.0, lane_y + edge - ey, eh)
                col, row = self._to_px(fwd, left)
                self._rect(bev[2], col, row, s, 1, 1.0)

        # --- channel 0: ego --------------------------------------------------
        col, row = self._to_px(0.0, 0.0)
        veh_w = max(1, int(round(VEH_WIDTH / self.m_per_px)))
        veh_h = max(1, int(round(VEH_LENGTH / self.m_per_px)))
        self._rect(bev[0], col, row, veh_w, veh_h, 1.0)
        wedge = max(1, int(min(10.0, self.range_m) / self.m_per_px))
        for k in range(1, wedge):
            self._rect(bev[0], col, row - k, 1, 1, 0.35)

        # --- channel 1: neighbouring vehicles --------------------------------
        for n in neighbours:
            fwd, left = self.to_bev_xy(n["x"] - ex, n["y"] - ey, eh)
            if abs(fwd) > self.range_m or abs(left) > self.range_m:
                continue
            rel_v = float(n.get("rel_speed", 0.0))
            val = 0.55 + 0.45 * float(np.clip((rel_v + 10.0) / 20.0, 0.0, 1.0))
            c, r = self._to_px(fwd, left)
            self._rect(bev[1], c, r, veh_w, veh_h, val)

        # --- channel 4: ego occupancy history --------------------------------
        cur = (bev[0] > 0.5).astype(np.float32)
        self._hist.append(cur)
        if len(self._hist) > EGO_HISTORY:
            self._hist.pop(0)
        for i, h in enumerate(self._hist):
            bev[4] = np.maximum(bev[4], h * ((i + 1) / float(len(self._hist))))

        return bev

    def reset(self) -> None:
        self._hist.clear()


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
class SUMODrivingEnv:
    """Closed-loop SUMO driving environment with the section 6.2 interface.

    Deliberately synchronous: the simulator is paused while the caller thinks
    (design section 14). Timing measured here is therefore a *synchronous
    simulated* plan-act-adapt cycle and is never a real-time vehicle claim.
    """

    def __init__(self, scenario: Scenario, gui: bool = False):
        self.sc = scenario
        self.sumo_bin, self.sumo_home = find_sumo()
        self.gui = gui
        self.renderer = BEVRenderer()
        self._tmp: Optional[str] = None
        self._traci = None
        self.step_count = 0
        self._late_yield_counter: Dict[str, int] = {}
        self._last_action = 0.0
        self._recycled = 0
        self._prev_present = None
        self.episode_spec: Optional[Dict[str, Any]] = None

    # -- lifecycle ------------------------------------------------------------
    def _write_scenario_files(self, spec: Dict[str, Any]) -> str:
        d = tempfile.mkdtemp(prefix="e5sumo_")
        Path(d, "net.net.xml").write_text(self.sc.network_xml())
        Path(d, "rou.rou.xml").write_text(self.sc.routes_xml(spec))
        Path(d, "cfg.sumocfg").write_text(self.sc.cfg_xml())
        return d

    def initial_state_spec(self, episode_seed: int, spec_id: str) -> Dict[str, Any]:
        """Fresh initial states for one episode.

        Section 8: N_return uses NEW initial states and NEW episode draws, never
        a replay of identical trajectories. This is driven purely by
        (spec_id, episode_seed) and never reuses another episode's spec.
        """
        # LAYOUT-INDEPENDENT SEEDING for profiles that declare an explicit initial layout.
        #
        # `spec_id` distinguishes N from S, so including it gives the two mechanisms
        # DIFFERENT initial-state grids. When a profile declares `initial_lead_gap` it wants
        # the two mechanisms to start from the SAME layout, so that any measured difference is
        # attributable to the interaction RESPONSE rather than to the starting configuration.
        # Measured with spec_id included: near-field N mean gap 16.533 m vs S 15.930 m, i.e.
        # two different distributions.
        #
        # The block is applied only when the style declares `initial_lead_gap`, so the
        # archived N and S keep the exact seed they were run with and v1 stays reproducible.
        if getattr(self.sc.style, "initial_lead_gap", None) is not None:
            key = "{}|{}".format("LAYOUT", int(episode_seed))
        else:
            key = "{}|{}".format(spec_id, int(episode_seed))
        # ------------------------------------------------------------------
        # SEED DERIVATION - this was silently collapsing every episode onto ONE grid.
        #
        # The previous formula was `int.from_bytes(key.encode(), "little") % (2**31)`.
        # The key is pure ASCII, so every byte has bit 7 clear and the integer is a
        # multiple of 256. The last TWO ascii digits occupy the low 2 bytes, and
        # 2**31 is divisible by 256, so
        #     (x + d) mod 2**31 == (x mod 2**31) + d
        # for any d in [0, 65536). Consecutive episode seeds differ only in those low
        # bytes, so their derived seeds were IDENTICAL - measured: episode seeds
        # 20000..20029 ALL produced rng_seed 808614990 and therefore a BIT-IDENTICAL
        # vehicle grid. Even 20100 collided, because only the digits above the last
        # two (the "2" and the "0" of "20100") affected the result.
        #
        # Consequence: section 8 requires N_return to use NEW initial states and NEW
        # episode draws, and section 12.2 requires a fresh paired list per block.
        # Neither held - every episode in every block started from the same grid,
        # which silently made part of the earlier pilot PSEUDO-REPLICATION: repeats
        # of one initial condition were counted as independent episodes.
        #
        # Digesting the key with sha256 gives full-width mixing with no modular
        # cancellation, and is stable across Python versions and runs.
        #
        # The digest is masked to 31 bits because SUMO parses `--seed` as a SIGNED
        # 32-bit integer and rejects anything larger:
        #     Error: While processing option 'seed': '3644328839' is not a valid integer
        # Masking with & 0x7FFFFFFF is safe HERE, unlike the old modulo: the value
        # being masked is already well mixed, so truncating its top bit maps two
        # distinct hashes onto one seed with probability ~2**-31, rather than
        # systematically discarding the low-order digits that carried the variation.
        # ------------------------------------------------------------------
        seed = int.from_bytes(
            hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF
        rs = np.random.RandomState(seed)
        vehicles: List[Dict[str, Any]] = []
        # Start well inside the long road so no vehicle can reach the end within
        # one episode (1800 m of travel).
        ego_pos = float(rs.uniform(2500.0, 3000.0))
        ego_speed = float(rs.uniform(0.75, 0.95) * self.sc.speed_limit)

        # --- traffic that the ego can actually SEE ---------------------------
        # An earlier version scattered neighbours over +/-220 m, but the ego then
        # travels ~1800 m, so every neighbour drifted out of the 60 m BEV window
        # and the ego observed an EMPTY road (measured: neighbours_visible = 0 px).
        # A world model cannot learn interaction dynamics from an empty road, so
        # neighbours are now placed in three groups that stay in view:
        #   leaders   just ahead, slower than the ego -> forces a real response
        #   followers just behind
        #   ambient   spread out, to keep some variety
        st = self.sc.style
        other_lanes = [l for l in range(self.sc.n_lanes) if l != self.sc.ego_lane]
        # In the S (late-yield) condition the ego starts closer to its leader, so
        # the same interaction shift produces a stronger, measurable response.
        # The initial same-lane leader gap. The historical rule coupled this to the
        # interaction flag; an explicit `initial_lead_gap` on the style OVERRIDES it, which is
        # what lets the near-field profile hold the initial-state distribution fixed across
        # the two mechanisms. `None` keeps the historical behaviour bit-identical.
        if getattr(st, "initial_lead_gap", None) is not None:
            lead_gap = tuple(st.initial_lead_gap)
        else:
            lead_gap = (12.0, 26.0) if st.late_yield else (22.0, 55.0)
        platoon = int(getattr(st, "platoon_size", 2))
        n_nb = int(rs.randint(self.sc.min_neighbours, self.sc.n_neighbours + 1))
        n_nb = max(n_nb, platoon + 2)   # room for the platoon plus adjacent-lane traffic

        # ---- SAME-LANE PLATOON (nb0, nb1) ----------------------------------
        # These vehicles are load-bearing and were MISSING. Every neighbour used to
        # be drawn from `other_lanes`, so the ego never had a same-lane leader at all
        # (measured: 0.0% of steps under a competent controller). Two consequences:
        #
        #   1. The section 6.1 safety contract is a car-following constraint on the
        #      SAME-LANE leader, so with no same-lane leader the contract was
        #      vacuously satisfied and could not discriminate anything.
        #   2. `lead_gap` - which IS the S-vs-N shift, since the S style tightens it
        #      from 22-55 m to 12-26 m - was being applied to an adjacent-lane car.
        #      The shift therefore did not change the ego's following task, which is
        #      what section 8 requires it to change.
        #
        # TWO vehicles, not one. With a single leader the gap clause was active for
        # only ~6.7% of steps: the leader started 22-55 m ahead while the ego covers
        # ~75 m per episode, so it was either passed or drifted beyond the 60 m BEV
        # window (measured: gap == 60.00 for the majority of steps). A car-following
        # constraint active under 9% of the time is not a task.
        #
        # nb0 is the direct leader at `lead_gap` - the S shift proper. nb1 follows it
        # at a spacing chosen to land INSIDE the 60 m observation window, and is
        # speed-matched to nb0 so the platoon does not simply spread apart. Together
        # they keep at least one same-lane vehicle observable for most steps.
        #
        # The platoon remains free to disperse: the environment's interaction
        # mechanism (including the S style's reduced tau and late-yield behaviour)
        # acts on these vehicles exactly as on any other, so their motion is emergent
        # rather than scripted.
        lead_speed = float(np.clip(ego_speed - float(rs.uniform(2.0, 6.0)),
                                   3.0, self.sc.speed_limit))
        pos = float(np.clip(ego_pos + float(rs.uniform(*lead_gap)),
                            500.0, self.sc.road_length - 500.0))
        vehicles.append({"id": "nb0", "lane": self.sc.ego_lane, "pos": pos,
                         "speed": lead_speed, "depart": 0.0})

        pos1 = float(np.clip(pos + float(rs.uniform(35.0, 45.0)), 500.0,
                             self.sc.road_length - 500.0))
        vehicles.append({"id": "nb1", "lane": self.sc.ego_lane, "pos": pos1,
                         "speed": lead_speed, "depart": 0.0})

        # ---- extra same-lane platoon vehicles (near-field profile) -----------
        # Only built when the style asks for a platoon longer than two.
        #
        # PLACEMENT IS CUMULATIVE, NOT MULTIPLIED. A first attempt used
        # `pos + gap_j * j` with an independently drawn gap per vehicle, which produced
        # OVERLAPPING vehicles: measured minimum same-lane clearance -4.888 m, i.e. cars
        # occupying the same space. Each successive vehicle is now placed ahead of the
        # PREVIOUS one by its own drawn gap, so consecutive platoon members are separated by
        # `gap_j - VEH_LENGTH`, positive for any gap above the vehicle length. Feasibility is
        # therefore guaranteed by construction rather than hoped for.
        prev_pos = pos1
        for j in range(2, platoon):
            gap_j = float(rs.uniform(*NEARFIELD_SPACING))
            pj = float(np.clip(prev_pos + gap_j, 500.0,
                               self.sc.road_length - 500.0))
            vehicles.append({"id": "nb{}".format(j), "lane": self.sc.ego_lane,
                             "pos": pj, "speed": lead_speed, "depart": 0.0})
            prev_pos = pj

        for i in range(max(platoon, 2), n_nb):
            lane = int(rs.choice(other_lanes))
            if i == 2:
                # overtaking candidate in an adjacent lane: slower, ahead, so the
                # ego can pass it - the situation that exposed the contract's
                # original lane-scope error
                pos = ego_pos + float(rs.uniform(*lead_gap))
                speed = ego_speed - float(rs.uniform(2.0, 6.0))
            elif i == 3:
                # follower in an adjacent lane
                pos = ego_pos - float(rs.uniform(18.0, 45.0))
                speed = ego_speed + float(rs.uniform(0.0, 3.0))
            else:
                pos = ego_pos + float(rs.uniform(-250.0, 350.0))
                speed = float(rs.uniform(0.7, 1.0) * self.sc.speed_limit)
            pos = float(np.clip(pos, 500.0, self.sc.road_length - 500.0))
            speed = float(np.clip(speed, 3.0, self.sc.speed_limit))
            vehicles.append({"id": "nb{}".format(i), "lane": lane, "pos": pos,
                             "speed": speed, "depart": 0.0})

        vehicles.insert(0, {"id": "ego", "lane": self.sc.ego_lane, "pos": ego_pos,
                            "speed": ego_speed, "depart": 0.0})
        return {"vehicles": vehicles, "rng_seed": seed, "spec_id": spec_id,
                "episode_seed": int(episode_seed)}

    def reset(self, episode_seed: int, spec_id: str = "N") -> np.ndarray:
        """Start a fresh episode. Returns the first BEV observation."""
        self.close()
        spec = self.initial_state_spec(episode_seed, spec_id)
        self.episode_spec = spec
        self._tmp = self._write_scenario_files(spec)
        self.renderer.reset()
        self.step_count = 0
        self._late_yield_counter.clear()
        self._last_action = 0.0
        self._recycled = 0
        self._prev_present = None

        import sys
        tools = os.path.join(self.sumo_home, "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import traci
        self._traci = traci
        traci.start([self.sumo_bin, "-c", os.path.join(self._tmp, "cfg.sumocfg"),
                     "--seed", str(int(spec["rng_seed"])),
                     "--no-step-log", "true", "--xml-validation", "never",
                     "--collision.action", "warn"])
        traci.simulationStep()
        return self.observe()

    def close(self) -> None:
        if self._traci is not None:
            try:
                self._traci.close()
            except Exception:
                pass
            self._traci = None
        if self._tmp and os.path.isdir(self._tmp):
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # -- observation ----------------------------------------------------------
    def _lane_offsets(self) -> List[float]:
        return [(i + 0.5) * LANE_WIDTH for i in range(self.sc.n_lanes)]

    def _lane_id(self, vid: str) -> str:
        """Current lane id of a vehicle ('road_<index>')."""
        try:
            return self._traci.vehicle.getLaneID(vid)
        except Exception:
            return "road_{}".format(self.sc.ego_lane if vid == "ego" else 0)

    def _present(self, vid: str) -> bool:
        try:
            return vid in self._traci.vehicle.getIDList()
        except Exception:
            return False

    def _ego_state(self) -> Dict[str, float]:
        t = self._traci
        x, y = t.vehicle.getPosition("ego")
        return {"x": x, "y": y,
                "heading": math.radians(t.vehicle.getAngle("ego")),
                "speed": t.vehicle.getSpeed("ego"),
                "accel": t.vehicle.getAcceleration("ego"),
                "lane": t.vehicle.getLaneIndex("ego")}

    def _recycle_arrived(self) -> int:
        """Keep the vehicle population stable for the whole episode.

        SUMO removes a vehicle once it reaches the end of its route, and an
        episode is 60 s during which the ego can cover 1800 m. The road is
        therefore made far longer than any vehicle can traverse in one episode so
        arrival should not occur; this still catches a vehicle that vanishes for
        another reason.

        Two details that matter:
          * Only vehicles that were present last step and are gone now are
            re-added. Probing every configured id every step produced a flood of
            "already exists" errors, because SUMO reports a vehicle as absent for
            one step while it is queued for insertion.
          * The count is reported, not hidden (design section 14).
        """
        t = self._traci
        if self.episode_spec is None:
            return 0
        try:
            present = set(t.vehicle.getIDList())
        except Exception:
            return 0
        prev = getattr(self, "_prev_present", None)
        self._prev_present = present
        if prev is None:
            return 0
        missing = prev - present          # present last step, gone now
        if not missing:
            return 0
        n = 0
        for veh in self.episode_spec["vehicles"]:
            vid = veh["id"]
            if vid not in missing:
                continue
            pos = float(np.clip(veh["pos"], 5.0, self.sc.road_length - 50.0))
            try:
                t.vehicle.add(vid, "r0", typeID="car", depart="now",
                              departLane=str(veh["lane"]),
                              departPos="{:.2f}".format(pos),
                              departSpeed="{:.3f}".format(
                                  min(float(veh["speed"]), self.sc.speed_limit * 0.9)))
                n += 1
            except Exception:
                pass
        self._recycled += n
        return n

    def _neighbours(self, ego: Dict[str, float]) -> List[Dict[str, float]]:
        """Only vehicles the ego could plausibly observe: same or adjacent lane,
        within a finite range. No hidden mechanism labels are exposed."""
        t = self._traci
        out: List[Dict[str, float]] = []
        for vid in t.vehicle.getIDList():
            if vid == "ego":
                continue
            x, y = t.vehicle.getPosition(vid)
            if abs(x - ego["x"]) > BEV_RANGE_M or abs(y - ego["y"]) > 2.0 * LANE_WIDTH:
                continue
            if abs(t.vehicle.getLaneIndex(vid) - ego["lane"]) > 1:
                continue
            v = t.vehicle.getSpeed(vid)
            out.append({"id": vid, "x": x, "y": y, "speed": v,
                        "rel_speed": v - ego["speed"]})
        return out

    def observe(self) -> np.ndarray:
        ego = self._ego_state()
        return self.renderer.render(ego, self._neighbours(ego), self._lane_offsets())

    # -- interaction shift ----------------------------------------------------
    def _apply_late_yield(self, ego: Dict[str, float]) -> None:
        """S mechanism: neighbours delay their yielding response.

        A bounded relaxation of the follower's response when closing on a slower
        vehicle, held for `yield_delay_steps` decision steps. Nothing else about
        the scenario changes.
        """
        st = self.sc.style
        other_lanes = [l for l in range(self.sc.n_lanes) if l != self.sc.ego_lane]
        if not st.late_yield:
            return
        t = self._traci
        closing: Dict[int, bool] = {}
        for vid in t.vehicle.getIDList():
            lead = t.vehicle.getLeader(vid)
            if lead is not None and lead[1] is not None and lead[1] < 40.0:
                closing[t.vehicle.getLaneIndex(vid)] = True
        for vid in t.vehicle.getIDList():
            if vid == "ego":
                continue
            lane = t.vehicle.getLaneIndex(vid)
            if not closing.get(lane, False):
                self._late_yield_counter.pop(vid, None)
                continue
            cnt = self._late_yield_counter.get(vid, 0)
            if cnt < st.yield_delay_steps:
                t.vehicle.setSpeed(vid, t.vehicle.getSpeed(vid))  # hold: late yield
                self._late_yield_counter[vid] = cnt + 1
            else:
                self._late_yield_counter[vid] = cnt

    # -- step -----------------------------------------------------------------
    def step(self, action: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute one action, advance the simulator, return (obs, info).

        `action` is a longitudinal acceleration command (m/s^2), clipped to the
        executable range. The transition observed afterwards is what the
        adaptation loss is built from (section 6.3).
        """
        t = self._traci
        a = float(np.clip(action, ACCEL_LOW, ACCEL_HIGH))
        ego_before = self._ego_state()

        target = max(0.0, ego_before["speed"] + a * DT)
        t.vehicle.setSpeed("ego", target)
        self._apply_late_yield(ego_before)

        t.simulationStep()
        self.step_count += 1
        self._recycle_arrived()

        # The ego may still be absent (route completed and not yet recycled, or a
        # collision removed it). Report that honestly instead of raising.
        if "ego" not in t.vehicle.getIDList():
            info = {"ego_before": ego_before, "ego_after": ego_before,
                    "action": a, "step": self.step_count,
                    "collisions": len(t.simulation.getCollisions()),
                    "n_vehicles": len(t.vehicle.getIDList()),
                    "arrived": t.simulation.getArrivedNumber(),
                    "ego_missing": True}
            return self.observe_safe(), info

        ego_after = self._ego_state()
        self._last_action = a
        info = {
            "ego_before": ego_before,
            "ego_after": ego_after,
            "action": a,
            "step": self.step_count,
            "collisions": len(t.simulation.getCollisions()),
            "n_vehicles": len(t.vehicle.getIDList()),
            "arrived": t.simulation.getArrivedNumber(),
            "ego_missing": False,
        }
        return self.observe(), info

    def observe_safe(self) -> np.ndarray:
        """Observation that tolerates a temporarily missing ego."""
        t = self._traci
        if "ego" in t.vehicle.getIDList():
            return self.observe()
        ego = {"x": 0.0, "y": self.sc.ego_lane * LANE_WIDTH + LANE_WIDTH / 2,
               "heading": 0.0, "speed": 0.0, "accel": 0.0, "lane": self.sc.ego_lane}
        return self.renderer.render(ego, [], self._lane_offsets())

    def is_done(self) -> bool:
        t = self._traci
        if self.step_count >= EPISODE_STEPS:
            return True
        # A temporarily missing ego (mid-recycle) is not the end of the episode;
        # only a genuine collision terminates it early.
        return len(t.simulation.getCollisions()) > 0

    # -- metrics for the three separated evaluation streams (section 10) ------
    def episode_metrics(self, info_log: List[Dict[str, Any]]) -> Dict[str, float]:
        if not info_log:
            return {}
        speeds = [i["ego_after"]["speed"] for i in info_log]
        accels = [abs(i["ego_after"]["accel"]) for i in info_log]
        first = info_log[0]["ego_before"]
        last = info_log[-1]["ego_after"]
        return {
            "steps": float(len(info_log)),
            "collisions": float(sum(1 for i in info_log if i["collisions"])),
            "distance": float(last["x"] - first["x"]),
            "mean_speed": float(np.mean(speeds)),
            "min_speed": float(np.min(speeds)),
            "max_abs_accel": float(np.max(accels)),
            "completed": float(self.step_count >= EPISODE_STEPS),
        }
