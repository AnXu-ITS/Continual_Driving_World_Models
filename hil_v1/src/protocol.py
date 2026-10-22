"""One wire definition: config/icd.json. Cross-machine timestamps are diagnostic only."""
from dataclasses import dataclass, replace
from enum import IntEnum
import json
from pathlib import Path
import struct
import zlib

SCHEMA_PATH = Path(__file__).resolve().parents[1] / 'config/icd.json'
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
Kind = IntEnum('Kind', SCHEMA['message_types'])
Role = IntEnum('Role', SCHEMA['roles'])
Clock = IntEnum('Clock', SCHEMA['clock_domains'])
Reason = IntEnum('Reason', SCHEMA['reasons'])
WIRE = struct.Struct('<' + ''.join(fmt for _, fmt in SCHEMA['fields']))
SIZE = SCHEMA['packet_bytes']
assert WIRE.size == SIZE

class PacketError(ValueError):
    def __init__(self, reason):
        self.reason = Reason(reason)
        super().__init__(self.reason.name)

@dataclass(frozen=True)
class Packet:
    kind: Kind
    role: Role
    clock: Clock
    run_id: int
    seq: int
    obs_seq: int = 0
    tick: int = 0
    monotonic_ns: int = 0
    deadline: int = 0
    model_hash: bytes = bytes(32)
    payload: tuple = (0.,)*8
    reason: Reason = Reason.OK
    valid_mask: int = 255
    flags: int = 0

    def encode(self):
        if len(self.model_hash) != 32 or len(self.payload) != 8:
            raise PacketError(Reason.LENGTH)
        packed = WIRE.pack(b'HIL1', SCHEMA['protocol_version'], int(self.kind), SIZE,
                           self.flags, int(self.role), int(self.clock), self.run_id, self.seq,
                           self.obs_seq, self.tick, self.monotonic_ns, self.deadline,
                           self.model_hash, *self.payload, int(self.reason), self.valid_mask, 0)
        return packed[:-4] + struct.pack('<I', zlib.crc32(packed[:-4]))

    @classmethod
    def decode(cls, wire):
        if len(wire) != SIZE:
            raise PacketError(Reason.LENGTH)
        if zlib.crc32(wire[:-4]) != struct.unpack('<I', wire[-4:])[0]:
            raise PacketError(Reason.CRC)
        v = WIRE.unpack(wire)
        if v[0] != b'HIL1' or v[1] != SCHEMA['protocol_version'] or v[3] != SIZE:
            raise PacketError(Reason.SCHEMA)
        try:
            return cls(Kind(v[2]), Role(v[5]), Clock(v[6]), v[7], v[8], v[9], v[10], v[11],
                       v[12], v[13], tuple(v[14:22]), Reason(v[22]), v[23], v[4])
        except ValueError as exc:
            raise PacketError(Reason.SCHEMA) from exc

    def changed(self, **kwargs):
        return replace(self, **kwargs)
