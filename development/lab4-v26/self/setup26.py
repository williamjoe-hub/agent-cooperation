"""Local evaluation helpers, independent of any submission package."""
import ctypes as c
import os
from pathlib import Path
import time
import gc
import sys
D=Path(__file__).resolve().parent
ROOT=next(p for p in D.parents if (p/'base'/'oj.zip').is_file() and (p/'public-maps.json').is_file())
WORK=ROOT/'self'
BASE=ROOT/'base'
sys.path[:0]=[str(WORK),str(BASE)]
if 'SELFPATH26'in os.environ:sys.path.insert(0,str(WORK/os.environ['SELFPATH26']))
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',NUMEXPR_NUM_THREADS='1',
  TEMP=str(WORK),TMP=str(WORK),XDG_CACHE_HOME=str(WORK/'cache'),JAX_PLATFORMS='cpu',JAX_ENABLE_COMPILATION_CACHE='false')
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
if sys.platform=='win32':
    w=c.windll.kernel32;handle=c.c_void_p(-1)
    assert w.SetPriorityClass(handle,0x4000) and w.GetPriorityClass(handle)==0x4000
def free_commit():
    if sys.platform!='win32':return 9000
    info=(c.c_ulonglong*16)()
    info[0]=c.sizeof(info)
    assert c.windll.psapi.GetPerformanceInfo(c.byref(info),info[0])
    return (info[2]-info[1])*info[10]//1048576
def mem():
    if sys.platform!='win32':return [0]*4
    info=(c.c_ulonglong*10)()
    info[0]=c.sizeof(info)
    assert c.windll.psapi.GetProcessMemoryInfo(handle,c.byref(info),info[0])
    return [int(info[i]//1048576)for i in (2,1,9,8)]
def power(cut=3600):
    if mem()[2]>1190:raise RuntimeError(('soft memory cap',mem()))
    first=True
    while free_commit()<cut:
        if first:print('await free commit',free_commit(),flush=True);first=False
        time.sleep(10)
def clear():
    paths=str(ROOT)
    for module in list(sys.modules.values()):
        if not module or not str(getattr(module,'__file__','')).startswith(paths):continue
        for item in vars(module).values():
            if callable(getattr(item,'cache_clear',None)):item.cache_clear()
    gc.collect()
def pin():
    if sys.platform!='win32':return
    a=c.c_ulonglong();b=c.c_ulonglong()
    assert w.GetProcessAffinityMask(handle,c.byref(a),c.byref(b))
    choices=[1<<i for i in range(64)if a.value>>i&1]
    assert w.SetProcessAffinityMask(handle,c.c_ulonglong(choices[2*len(choices)//3]))
def check():
    import hashlib,zipfile
    key=hashlib.sha256((BASE/'oj.zip').read_bytes()).hexdigest()
    assert key=='e20294d6e19d9175e2ceec650500f927a34ec2b63bc70afa964aca16a614080e'
    with zipfile.ZipFile(BASE/'oj.zip')as source:
        for p in source.namelist():
            assert (BASE/p).read_bytes()==source.read(p),p
    return key

power()
import numpy as np
import json
from dynamics import initial,step,encode,decode
from core import kitchen
PUBLIC=json.loads((ROOT/'public-maps.json').read_text(encoding='utf-8'))
def public(i):
    obs=initial(PUBLIC[i],29000000)
    return kitchen(obs),tuple(map(tuple,obs['objects']))
def generator():
    # Add the unmodified simulator only for offline map generation.
    if not (ROOT.parent/'lab4-v24'/'base'/'arena'/'maps.py').is_file():
        raise FileNotFoundError('offline arena module unavailable')
    sys.path.append(str(ROOT.parent/'lab4-v24'/'base'))
    from arena.maps import generate
    return generate
def starts(k):
    # Uniform full support for both random connected positions. Separated
    # rooms are treated in both control orders.
    for s in k.moves:
        for t in k.moves:
            if s//4==t//4:continue
            if k.bridge and ((s in k.feed)==(t in k.feed)):continue
            yield s,t,1,1,(23,)*len(k.pots),()


OLD=ROOT.parent/'lab4-v25'/'self'

