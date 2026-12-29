"""Check Windows commit allowance ahead of an optional CPU-heavy experiment."""
import time,os,sys,ctypes
def available():
    if os.name!='nt':return 16384
    class Info(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint),('load',ctypes.c_uint)]+[(s,ctypes.c_ulonglong)for s in ('total','free','commit','available','virtual','avirtual','extra')]
    val=Info()
    val.size=ctypes.sizeof(val)
    return val.available//(1<<20) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(val)) else 4096
def guard(mib):
    s=time.time()
    while available()<mib:time.sleep(7+os.getpid()%5)
    print('commit available',available(),'MiB waited',round(time.time()-s),flush=True)
if __name__=='__main__':guard(int(sys.argv[1]))

