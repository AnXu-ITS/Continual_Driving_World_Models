import sys
from pathlib import Path
import zlib
import struct
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.protocol import Packet, PacketError, Kind, Role, Clock, Reason, SIZE
from src.guard import Guard
HASH=bytes(range(32))

def obs(seq=1,tick=0):
    return Packet(Kind.OBS,Role.PERFORMANCE,Clock.PLANT,10,seq,seq,tick,
                  payload=(0.,12.,0.,-3.,12.,23.,12.,1.))
def cmd(seq=1,obs_seq=1,deadline=40):
    return Packet(Kind.PROPOSED_CMD,Role.LAPTOP,Clock.HOST,10,seq,obs_seq,deadline=deadline,
                  model_hash=HASH,payload=(1.,)*1+(0.,)*7)
def ready():
    g=Guard(10,HASH)
    g.reset_at_boundary(0)
    assert g.receive(obs().encode(),0,'obs')==Reason.OK
    assert g.receive(cmd().encode(),0,'command')==Reason.OK
    return g

def test_exact_wire_roundtrip_above_float_integer_precision():
    p=cmd(seq=2**63+21).changed(monotonic_ns=2**63+73)
    assert len(p.encode())==168
    assert Packet.decode(p.encode())==p

@pytest.mark.parametrize('index',[0,4,16,64,100,167])
def test_crc_every_region(index):
    b=bytearray(cmd().encode()); b[index]^=1
    with pytest.raises(PacketError) as e: Packet.decode(b)
    assert e.value.reason==Reason.CRC

def test_schema_rejected_even_with_good_crc():
    b=bytearray(cmd().encode());b[4]=2;b[-4:]=struct.pack('<I',zlib.crc32(b[:-4]))
    with pytest.raises(PacketError) as e: Packet.decode(b)
    assert e.value.reason==Reason.SCHEMA

@pytest.mark.parametrize('packet,expected',[
    (cmd(seq=1),Reason.REPLAY), (cmd(seq=0),Reason.REPLAY),
    (cmd(seq=2).changed(model_hash=bytes(32)),Reason.VERSION),
    (cmd(seq=2,obs_seq=999),Reason.OBS_MISMATCH),
    (cmd(seq=2,deadline=0),Reason.EXPIRED),
    (cmd(seq=2,deadline=41),Reason.EXPIRED),
    (cmd(seq=2).changed(payload=(float('nan'),)*8),Reason.NONFINITE),
    (cmd(seq=2).changed(payload=(3.,)+(0.,)*7),Reason.BOUNDS),
    (cmd(seq=2).changed(run_id=11),Reason.RUN),
    (cmd(seq=2).changed(role=Role.PERFORMANCE),Reason.ROLE)])
def test_invalid_commands_latch_fallback(packet,expected):
    g=ready()
    assert g.receive(packet.encode(),1,'command')==expected
    assert not g.step(1)[2]
    assert g.receive(cmd(seq=3).encode(),2,'command')==Reason.LATCHED

def test_silence_and_heartbeat_do_not_hold_command_forever():
    g=ready()
    for tick in range(1,44):
        g.receive(obs(tick+1,tick).encode(),tick,'obs')
        g.receive(cmd(tick+1).changed(kind=Kind.HEARTBEAT).encode(),tick,'command')
        _,reason,active=g.step(tick)
        if tick>=40: assert not active
    assert any(e['reason']=='CMD_TIMEOUT' for e in g.events if e['event']=='fallback')

def test_observation_silence_and_stale_command():
    g=ready();assert not g.step(5)[2];assert g.reason==Reason.OBS_STALE
    g.reset_at_boundary(6)
    assert g.receive(cmd(seq=2).encode(),6,'command')==Reason.OBS_STALE

def test_delayed_command_and_reconnect_require_boundary_reset():
    g=ready()
    for t in range(1,21):g.receive(obs(t+1,t).encode(),t,'obs')
    assert g.receive(cmd(seq=2).encode(),20,'command')==Reason.EXPIRED
    assert g.receive(cmd(seq=3,obs_seq=21,deadline=60).encode(),20,'command')==Reason.LATCHED
    g.reset_at_boundary(21)
    assert g.receive(cmd(seq=3,obs_seq=21,deadline=60).encode(),21,'command')==Reason.OK

def test_replay_observation_and_freshness_in_own_clock_only():
    g=ready()
    assert g.receive(obs().changed(monotonic_ns=2**63).encode(),1,'obs')==Reason.REPLAY
    g=ready()
    assert g.receive(obs(2,1).changed(monotonic_ns=1).encode(),1,'obs')==Reason.OK
    assert g.step(1)[2]

def test_version_change_explicit_boundary_and_rebuild_needed():
    g=ready();other=bytes([9])*32
    g.reset_at_boundary(1,other)
    assert g.receive(cmd(seq=2).encode(),1,'command')==Reason.VERSION
    g.reset_at_boundary(2,other)
    assert g.receive(cmd(seq=3).changed(model_hash=other).encode(),2,'command')==Reason.OK

def test_unknown_lengths_stop_active():
    g=ready();assert g.receive(b'',1,'command')==Reason.LENGTH
    assert not g.step(1)[2]

def test_invalid_observation_mask():
    g=ready();assert g.receive(obs(2,1).changed(valid_mask=127).encode(),1,'obs')==Reason.NONFINITE
