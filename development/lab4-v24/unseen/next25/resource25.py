"""Local benchmark watchdog. Do not load a model when system commit is constrained."""
import os,time,ctypes
def free_mib():
    if os.name!='nt':return 16384
    class Stats(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint),('load',ctypes.c_uint)]+[(n,ctypes.c_ulonglong)for n in ('physical','availphys','total','available','virt','avvirt','ex')]
    p=Stats()
    p.size=ctypes.sizeof(p)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(p)):return p.available/1048576
    return 16384
def wait():
    while free_mib()<2048:
        print('holding until 2 GiB free',round(free_mib()),flush=True)
        time.sleep(15)
if __name__=='__main__':print(free_mib())
