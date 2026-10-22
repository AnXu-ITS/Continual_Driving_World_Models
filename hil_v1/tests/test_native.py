import ctypes
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.protocol import Packet,Kind,Role,Clock,Reason
from src.plant import Plant,Initial
from src.guard import Guard
U8=ctypes.c_uint8;D=ctypes.c_double

@pytest.fixture
def lib():
    library=ctypes.CDLL(str(ROOT/'build/hil_runtime.dll'))
    library.hil_plant_step.argtypes=[ctypes.POINTER(U8),D,ctypes.POINTER(D),ctypes.POINTER(U8),ctypes.POINTER(U8),ctypes.POINTER(D)]
    library.hil_guard_step.argtypes=[ctypes.POINTER(U8),D,ctypes.POINTER(U8),D,ctypes.POINTER(U8),ctypes.POINTER(D),ctypes.POINTER(U8),ctypes.POINTER(U8),ctypes.POINTER(D)]
    return library

@pytest.mark.parametrize('regime',['N','S'])
def test_c_and_python_plant_full_trajectory(lib,regime):
    lib.hil_plant_init();py=Plant(regime,max_ticks=500)
    p=(D*10)(20,0 if regime=='N' else 1,0,11,-8,12.5,28,12.5,500,0)
    out,ack,log=(U8*168)(),(U8*168)(),(D*20)()
    for t in range(500):
        cmd=Packet(Kind.APPROVED_CMD,Role.BASELINE,Clock.GUARD,20,t+1,t+1,t+1,deadline=t+5,payload=(1.5,)+(0.,)*7)
        b=(U8*168).from_buffer_copy(cmd.encode())
        lib.hil_plant_step(b,168,p,out,ack,log)
        obs,_,_=py.step(1.5)
        assert np.allclose(Packet.decode(bytes(out)).payload,obs,atol=1e-11,rtol=0)
        assert abs(Packet.decode(bytes(ack)).payload[1]-py.actual)<1e-12

@pytest.mark.parametrize('fault',['none','crc','version','replay','nan','drop','obs_drop'])
def test_c_python_supervisor_agree(lib,fault):
    lib.hil_guard_init();hash_value=bytes(range(32));py=Guard(20,hash_value);py.reset_at_boundary(0)
    par=(D*4)(20,0,0,0);hashes=(U8*32).from_buffer_copy(hash_value)
    out,ack,log=(U8*168)(),(U8*168)(),(D*16)()
    for t in range(60):
        o=Packet(Kind.OBS,Role.PERFORMANCE,Clock.PLANT,20,t+1,t+1,t+1,payload=(0.,12.,0.,-3.,12.,23.,12.,1.))
        ow=o.encode();ol=168
        if fault=='obs_drop' and t>=10:ol=0
        cw=bytes(168);cl=0
        if t%20==0 and not(fault=='drop' and t>=20):
            c=Packet(Kind.PROPOSED_CMD,Role.LAPTOP,Clock.HOST,20,t+1,t+1,deadline=t+41,model_hash=hash_value,payload=(1.,)+(0.,)*7)
            if t==20:
                if fault=='version':c=c.changed(model_hash=bytes(32))
                if fault=='replay':c=c.changed(seq=1)
                if fault=='nan':c=c.changed(payload=(float('nan'),)+(0.,)*7)
            cw=c.encode();cl=168
            if fault=='crc' and t==20:cw=cw[:100]+bytes([cw[100]^1])+cw[101:]
        if ol:py.receive(ow,t,'obs')
        if cl:py.receive(cw,t,'command')
        output,reason,active=py.step(t)
        lib.hil_guard_step((U8*168).from_buffer_copy(ow),ol,(U8*168).from_buffer_copy(cw),cl,hashes,par,out,ack,log)
        cack=Packet.decode(bytes(ack))
        assert abs(cack.payload[1]-output)<1e-12
        assert cack.payload[2]==int(active)
        assert cack.reason==reason

def test_plant_waits_for_active_supervisor_then_watchdogs_independently(lib):
    lib.hil_plant_init();par=(D*10)(20,0,0,11,-8,12.5,28,12.5,500,1)
    out,ack,log=(U8*168)(),(U8*168)(),(D*20)()
    for tick in range(10):
        lib.hil_plant_step((U8*168)(),0,par,out,ack,log)
        assert Packet.decode(bytes(out)).payload[0]==0
        assert Packet.decode(bytes(ack)).payload[1]==0
    proposed=Packet(Kind.PROPOSED_CMD,Role.LAPTOP,Clock.HOST,20,1,deadline=15,payload=(1.,)+(0.,)*7)
    lib.hil_plant_step((U8*168).from_buffer_copy(proposed.encode()),168,par,out,ack,log)
    assert Packet.decode(bytes(out)).payload[0]==0
    approved=Packet(Kind.APPROVED_CMD,Role.BASELINE,Clock.GUARD,20,1,deadline=15,payload=(1.,)+(0.,)*7)
    lib.hil_plant_step((U8*168).from_buffer_copy(approved.encode()),168,par,out,ack,log)
    assert Packet.decode(bytes(out)).payload[0]>0
    for _ in range(10):lib.hil_plant_step((U8*168)(),0,par,out,ack,log)
    assert Packet.decode(bytes(ack)).reason==Reason.CMD_TIMEOUT
    assert Packet.decode(bytes(ack)).payload[0]==-1
