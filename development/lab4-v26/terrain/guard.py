"""Offline watchdog, never imported by submission code."""
import ctypes,os,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
if os.name=='nt':
    assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
for name in ('TMP','TEMP','TMPDIR'):os.environ[name]=str(HERE)

class Stats(ctypes.Structure):
    _fields_=[('size',ctypes.c_uint),('load',ctypes.c_uint)]+[(k,ctypes.c_ulonglong)for k in 'physical availphys total available virt avvirt ex'.split()]
class PMC(ctypes.Structure):
    _fields_=[('size',ctypes.c_ulong),('pg',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in 'wp w pp p np n ps psp b'.split()]
def mem():
    if os.name!='nt':return [0.,0.]
    m=PMC()
    m.size=ctypes.sizeof(m)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.size)
    return [round(u/1048576,2)for u in (m.b,m.psp)]
def free():
    if os.name!='nt':return 9000
    m=Stats()
    m.size=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.available//1048576)
def pause():
    while free()<3700:
        print('system waiting',mem(),free(),flush=True)
        time.sleep(12)
def check(limit=None):
    current=mem()[0]
    if current>int(limit or os.getenv('MAX_MIB','645')):
        raise MemoryError(f'private commit {current} MiB')
    return current
if __name__=='__main__': print(mem(),free())

