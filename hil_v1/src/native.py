"""Host simulation wrapper around exactly the C code compiled for targets."""
import ctypes
from pathlib import Path
from .protocol import Packet
ROOT=Path(__file__).resolve().parents[1]
U8,D=ctypes.c_uint8,ctypes.c_double

class Native:
    def __init__(self):
        self.lib=ctypes.CDLL(str(ROOT/'build/hil_runtime.dll'))
        self.lib.hil_plant_step.argtypes=[ctypes.POINTER(U8),D,ctypes.POINTER(D),ctypes.POINTER(U8),ctypes.POINTER(U8),ctypes.POINTER(D)]
        self.lib.hil_guard_step.argtypes=[ctypes.POINTER(U8),D,ctypes.POINTER(U8),D,ctypes.POINTER(U8),ctypes.POINTER(D),ctypes.POINTER(U8),ctypes.POINTER(U8),ctypes.POINTER(D)]
        self.a,self.b=(U8*168)(),(U8*168)()

    def init_plant(self,params):
        self.params=(D*10)(*params);self.log=(D*20)();self.lib.hil_plant_init()

    def plant(self,wire=None):
        data=(U8*168).from_buffer_copy(wire or bytes(168))
        self.lib.hil_plant_step(data,168 if wire else 0,self.params,self.a,self.b,self.log)
        return bytes(self.a),bytes(self.b),list(self.log)

    def init_guard(self,run_id,model_hash):
        self.params=(D*4)(run_id,0,0,0);self.hash=(U8*32).from_buffer_copy(model_hash)
        self.log=(D*16)();self.lib.hil_guard_init()

    def guard(self,obs=None,command=None):
        ow=(U8*168).from_buffer_copy(obs or bytes(168));cw=(U8*168).from_buffer_copy(command or bytes(168))
        self.lib.hil_guard_step(ow,168 if obs else 0,cw,168 if command else 0,self.hash,self.params,self.a,self.b,self.log)
        return bytes(self.a),bytes(self.b),list(self.log)
