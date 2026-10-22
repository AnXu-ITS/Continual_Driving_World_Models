"""Independent fixed-rule command supervisor, driven by its own 10 ms ticks.

No torch/model import. Heartbeats never extend command TTL. Faults latch until an
explicit episode-boundary reset. Plant tick freshness uses latest received OBS,
while local timeouts use only this guard's clock.
"""
from collections import OrderedDict
from dataclasses import dataclass
import math
import json
from pathlib import Path
from .protocol import Packet, PacketError, Kind, Role, Clock, Reason
CONFIG=json.loads((Path(__file__).resolve().parents[1]/'config/development.json').read_text())

@dataclass(frozen=True)
class GuardConfig:
    obs_timeout_ticks: int = CONFIG['observation_timeout_ticks']
    command_timeout_ticks: int = CONFIG['command_hold_ticks']
    max_validity_ticks: int = CONFIG['command_hold_ticks']
    admission_observation_age_ticks: int = CONFIG['admission_observation_age_ticks']
    min_accel: float = -2.0
    max_accel: float = 2.0
    slew_per_tick: float = .2
    no_state_accel: float = -1.0
    max_observation_records: int = 64

class Guard:
    def __init__(self, run_id, approved_hash, config=GuardConfig()):
        if len(approved_hash) != 32:
            raise ValueError('SHA256 required')
        self.run_id, self.approved_hash, self.config = run_id, approved_hash, config
        self.observations = OrderedDict()
        self.last_obs_seq = self.last_command_seq = -1
        self.obs_local_tick = self.command_local_tick = -10**9
        self.latest = self.command = None
        self.output = 0.0
        self.reason = Reason.INIT
        self.active = False
        self.recovery_armed = False
        self.events = []

    def reset_at_boundary(self, tick, approved_hash=None):
        if approved_hash is not None:
            if len(approved_hash) != 32:
                raise ValueError('SHA256 required')
            self.approved_hash = approved_hash
        self.active, self.recovery_armed = False, True
        self.command = None
        self.reason = Reason.INIT
        self.events.append({'tick': tick, 'event': 'boundary_reset', 'hash': self.approved_hash.hex()})

    def fault(self, reason, tick):
        self.active = self.recovery_armed = False
        self.command = None
        self.reason = Reason(reason)
        self.events.append({'tick': tick, 'event': 'fallback', 'reason': self.reason.name})
        return self.reason

    def receive(self, wire, tick, channel):
        try:
            packet = Packet.decode(wire)
        except PacketError as exc:
            return self.fault(exc.reason, tick)
        if packet.run_id != self.run_id:
            return self.fault(Reason.RUN, tick)
        if channel == 'obs':
            if packet.kind != Kind.OBS or packet.role != Role.PERFORMANCE or packet.clock != Clock.PLANT:
                return self.fault(Reason.ROLE, tick)
            if packet.seq <= self.last_obs_seq or (self.latest and packet.tick <= self.latest.tick):
                return self.fault(Reason.REPLAY, tick)
            if packet.valid_mask != 255 or not all(math.isfinite(v) for v in packet.payload):
                return self.fault(Reason.NONFINITE, tick)
            self.latest, self.last_obs_seq, self.obs_local_tick = packet, packet.seq, tick
            self.observations[packet.seq] = packet
            while len(self.observations) > self.config.max_observation_records:
                self.observations.popitem(last=False)
            return Reason.OK
        if channel != 'command' or packet.role != Role.LAPTOP or packet.clock != Clock.HOST:
            return self.fault(Reason.ROLE, tick)
        if packet.kind == Kind.HEARTBEAT:
            return Reason.OK  # purely diagnostic; cannot refresh OBS or command
        if packet.kind != Kind.PROPOSED_CMD:
            return self.fault(Reason.TYPE, tick)
        if packet.seq <= self.last_command_seq:
            return self.fault(Reason.REPLAY, tick)
        if packet.model_hash != self.approved_hash:
            return self.fault(Reason.VERSION, tick)
        obs = self.observations.get(packet.obs_seq)
        if obs is None:
            return self.fault(Reason.OBS_MISMATCH, tick)
        if tick - self.obs_local_tick >= self.config.obs_timeout_ticks:
            return self.fault(Reason.OBS_STALE, tick)
        if not (obs.tick < packet.deadline <= obs.tick + self.config.max_validity_ticks):
            return self.fault(Reason.EXPIRED, tick)
        if self.latest.tick >= packet.deadline:
            return self.fault(Reason.EXPIRED, tick)
        if self.latest.tick - obs.tick >= self.config.admission_observation_age_ticks:
            return self.fault(Reason.EXPIRED, tick)
        if not all(math.isfinite(v) for v in packet.payload):
            return self.fault(Reason.NONFINITE, tick)
        if not self.config.min_accel <= packet.payload[0] <= self.config.max_accel:
            return self.fault(Reason.BOUNDS, tick)
        if not (self.active or self.recovery_armed):
            return Reason.LATCHED
        self.command, self.last_command_seq, self.command_local_tick = packet, packet.seq, tick
        self.active, self.recovery_armed, self.reason = True, False, Reason.OK
        self.events.append({'tick': tick, 'event': 'accepted', 'seq': packet.seq, 'obs_seq': packet.obs_seq})
        return Reason.OK

    def step(self, tick):
        cfg = self.config
        if self.active:
            if tick - self.obs_local_tick >= cfg.obs_timeout_ticks:
                self.fault(Reason.OBS_STALE, tick)
            elif tick - self.command_local_tick >= cfg.command_timeout_ticks:
                self.fault(Reason.CMD_TIMEOUT, tick)
            elif self.latest.tick >= self.command.deadline:
                self.fault(Reason.EXPIRED, tick)
        fresh = self.latest is not None and tick - self.obs_local_tick < cfg.obs_timeout_ticks
        if self.active:
            requested = self.command.payload[0]
        elif fresh:
            s = self.latest.payload
            requested = -2.0 if s[2] >= 1 and s[5] < max(3.0, s[1]*1.0) else -1.0
        else:
            requested = cfg.no_state_accel
        requested = min(cfg.max_accel, max(cfg.min_accel, requested))
        self.output += min(cfg.slew_per_tick, max(-cfg.slew_per_tick, requested-self.output))
        return self.output, self.reason, self.active
