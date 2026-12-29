"""Collect geometric interval edges from the V22-S planner, compressing clocks."""
from kit24 import *
from time24 import *
from collections import Counter
from compose19 import tables,key
import ctypes,ctypes.wintypes as win,gc
def memory():
    class PE(ctypes.Structure):
        _fields_=[('cb',win.DWORD),('pf',win.DWORD)]+[(name,ctypes.c_size_t)for name in ('peak','now','q1','q2','p1','p2','page','highpage','priv')]
    p=PE();p.cb=ctypes.sizeof(p)
    h=ctypes.c_void_p(-1)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(h,ctypes.byref(p),p.cb)
    return [round(x/1048576)for x in (p.peak,p.now,p.highpage,p.priv)]
def tidy():
    names=['branch15','replan14','work_self','joint11','transfer8','team','robust','swarmteam']
    for mod in names:
        if mod in sys.modules:
            for x in vars(sys.modules[mod]).values():
                if hasattr(x,'cache_clear'):x.cache_clear()
    gc.collect()
def gather(k):
    # Rebuild one graph at a time. The release planner already constructs them.
    C=canon(k,-1)
    idx={};adj=[]
    def put(z):
        p,r=key(C,pstate(z))
        j=idx.get(p)
        if j is None:
            j=idx[p]=len(adj);adj.append({})
        return j,r
    it=tables(k)
    pos=0
    while True:
        try:
            ids,links,times,choice,end=next(it)
        except StopIteration:break
        if len(choice)>1:
            nodes=[put(z)for z in ids]
            missing=getattr(choice,'missing',{})
            for row,(lo,hi) in enumerate(zip(choice.ptr,choice.ptr[1:]+[len(links)])):
                a,left=nodes[row]
                targets=adj[a]
                for i in range(lo,hi):
                    rec=links[i]
                    j,inc,p=rec[:3]
                    if not p:continue
                    if j>=len(nodes):
                        if i not in missing:continue
                        b,right=put(missing[i])
                    else:b,right=nodes[j]
                    flip=left^right^bool(len(rec)==4 and rec[3])
                    tag=b,flip
                    known=targets.get(tag)
                    if known is not None and len(known[1])<=len(p):continue
                    actions=bytes(((6*y+x)if left else 6*x+y)for x,y in p if x!=4 or y!=4)
                    if actions:targets[tag]=inc,actions
            pos+=1
            del nodes
        del ids,links,times,choice
        tidy()
    return list(idx),adj
def archive(f,i):
    q=prev(f,i if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0))
    start=time.perf_counter()
    data=gather(k)
    name=D/'graphs'/f'{f}-{i}.bin'
    name.write_bytes(zlib.compress(pickle.dumps(data,protocol=5),1))
    print(f,i,len(data[0]),sum(map(len,data[1])),round(time.perf_counter()-start,2),memory(),flush=True)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('families',nargs='+')
    a.add_argument('--idx',nargs='+',type=int,default=range(6))
    p=a.parse_args()
    (D/'graphs').mkdir(exist_ok=True)
    for f in p.families:
        for i in p.idx:
            archive(f,i)
