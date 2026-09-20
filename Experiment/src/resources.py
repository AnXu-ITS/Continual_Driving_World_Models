"""Measured process counters and explicitly separated payload accounting (no psutil)."""
import ctypes, os, sys
import numpy as np
import torch

def tensor_bytes(obj):
    if isinstance(obj, torch.Tensor): return obj.numel()*obj.element_size()
    if isinstance(obj, dict): return sum(tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list,tuple)): return sum(tensor_bytes(v) for v in obj)
    return 0

def object_bytes(obj, seen=None):
    """Python resident object estimate, not process RSS; shared objects counted once."""
    seen=set() if seen is None else seen
    if id(obj) in seen: return 0
    seen.add(id(obj)); n=sys.getsizeof(obj)
    if isinstance(obj,dict): n+=sum(object_bytes(k,seen)+object_bytes(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple,set)): n+=sum(object_bytes(v,seen) for v in obj)
    elif hasattr(obj,'__dict__'): n+=object_bytes(vars(obj),seen)
    return n

def process_memory():
    result={'pid':os.getpid(),'rss_bytes':None,'process_lifetime_peak_rss_bytes':None,
            'GPU_used_for_training':False,'GPU_peak_allocated_bytes':None,'energy_joules':None}
    if os.name=='nt':
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        p=PMC();p.cb=ctypes.sizeof(p)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=wintypes.HANDLE
        api=ctypes.WinDLL('psapi',use_last_error=True)
        api.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
        if api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb):
            result.update(rss_bytes=p.WorkingSetSize,process_lifetime_peak_rss_bytes=p.PeakWorkingSetSize)
    return result
