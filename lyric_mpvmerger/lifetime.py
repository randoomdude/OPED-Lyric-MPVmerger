"""Make Windows terminate decoders and inference children when mpv cancels a resolver."""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def child_job():
    import ctypes as c
    from ctypes import wintypes as w

    class Limits(c.Structure):
        _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
                    ("minimum_working_set", c.c_size_t), ("maximum_working_set", c.c_size_t),
                    ("active_processes", w.DWORD), ("affinity", c.c_size_t), ("priority", w.DWORD),
                    ("scheduling", w.DWORD)]

    class Extended(c.Structure):
        _fields_ = [("basic", Limits), ("io_counters", c.c_uint64 * 6), ("memory_limits", c.c_size_t * 4)]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        return None
    limits = Extended()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(handle, 9, c.byref(limits), c.sizeof(limits)):
        kernel.CloseHandle(handle)
        return None
    return kernel, handle


def own_process(p):
    if os.name == "nt":
        job = child_job()
        if job:
            kernel, handle = job
            kernel.AssignProcessToJobObject(handle, int(p._handle))
