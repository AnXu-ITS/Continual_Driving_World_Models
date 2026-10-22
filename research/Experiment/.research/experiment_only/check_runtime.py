"""Read-only runtime identity and actual Windows working-directory verification."""
import ctypes,json,sys,msvcrt
from ctypes import wintypes
from workflow import ROOT,AREA,load,write,now,frozen,protect_check,control,ProcessHandle
def cwd(pid):
    assert ctypes.sizeof(ctypes.c_void_p)==8
    class PBI(ctypes.Structure):
        _fields_=[('r1',ctypes.c_void_p),('peb',ctypes.c_void_p),('r2',ctypes.c_void_p*2),('pid',ctypes.c_void_p),('r3',ctypes.c_void_p)]
    class US(ctypes.Structure):
        _fields_=[('length',wintypes.USHORT),('max',wintypes.USHORT),('buffer',ctypes.c_void_p)]
    k=ctypes.WinDLL('kernel32',use_last_error=True);n=ctypes.WinDLL('ntdll')
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.ReadProcessMemory.argtypes=[wintypes.HANDLE,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t)]
    k.CloseHandle.argtypes=[wintypes.HANDLE];n.NtQueryInformationProcess.argtypes=[wintypes.HANDLE,ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_void_p]
    h=k.OpenProcess(0x0400|0x0010,False,pid)
    if not h:raise ctypes.WinError(ctypes.get_last_error())
    def read(addr,obj,size=None):
        got=ctypes.c_size_t();size=ctypes.sizeof(obj) if size is None else size
        if not k.ReadProcessMemory(h,addr,ctypes.byref(obj),size,ctypes.byref(got)):raise ctypes.WinError(ctypes.get_last_error())
        assert got.value==size
        return obj
    try:
        p=PBI();assert n.NtQueryInformationProcess(h,0,ctypes.byref(p),ctypes.sizeof(p),None)==0
        params=read(p.peb+0x20,ctypes.c_void_p()).value
        text=read(params+0x38,US());assert 0<text.length<32768
        raw=read(text.buffer,ctypes.create_string_buffer(text.length),text.length)
        return raw.raw.decode('utf-16-le')
    finally:k.CloseHandle(h)
def main():
    frozen();protection=protect_check();c=control();q=load(AREA/'QUEUE_STATUS.json')
    identities=[]
    for pid in [c['old_coordinator']['ProcessId'],c['active_original_worker_pid'],q['pid']]:
        try:
            h=ProcessHandle(pid)
            identities.append({'pid':pid,'created_utc':h.created,'running_or_suspended':h.running(),'actual_cwd':cwd(pid)})
            h.close()
        except ProcessLookupError:identities.append({'pid':pid,'absent':True})
    singleton=False
    with (AREA/'queue.lock').open('r+b') as f:
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:singleton=True
        else:msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    import workflow
    old=workflow.load
    try:
        workflow.load=lambda p:{}
        try:control()
        except RuntimeError:missing_control_rejected=True
        else:missing_control_rejected=False
    finally:workflow.load=old
    out={'time':now(),'processes':identities,'singleton_lock_held':singleton,'missing_control_rejected':missing_control_rejected,'protection':protection,'frozen_hashes_match':True}
    write(AREA/'runtime_verification.json',out);print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
