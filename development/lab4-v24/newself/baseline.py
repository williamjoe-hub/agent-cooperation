import sys, os, gc, time, json, ctypes as ct
from pathlib import Path
import numpy as np
from arena.maps import generate
from core import kitchen, choose
from dynamics import step, encode, decode, initial
from pair22 import Team, area
D=Path(__file__).resolve().parent
def mem():
    a=(ct.c_ulonglong*10)()
    a[0]=ct.sizeof(a)
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(a),ct.sizeof(a))
    return [v//1048576 for v in (a[2],a[1],a[9],a[8])]
def avail():
    a=(ct.c_ulonglong*8)()
    a[0]=ct.sizeof(a)
    assert ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(a))
    return a[4]//1048576
def clean():
    for m in sorted(sys.modules):
        mod=sys.modules[m]
        if not mod or not hasattr(mod,'__file__') or not str(getattr(mod,'__file__')).startswith(str(D.parent/'base')):continue
        for x in mod.__dict__.values():
            if hasattr(x,'cache_clear'):x.cache_clear()
    gc.collect()
FAM=['multiroom','ring','bottleneck','open','handoff']
SETS={'train':2514700,'dev':3277100,'test':4192800}
def seeds(f,m,n=16):
    return [11000+23*m+f*2000+i for i in range(n)]
def maps(split,n,fs=FAM):
    for m in range(n):
        for f in fs:
            yield f,SETS[split]+FAM.index(f)*10000+31*m
def calc(f,m,n=16,profile=False,path=D/'records'):
    spec=generate(f,m)
    t0=time.perf_counter()
    obs=[initial(spec,i) for i in seeds(FAM.index(f),m%10000,n)]
    k=kitchen(obs[0])
    opt=choose(k.vector,dict(np.load(D.parent/'base/model.npz')))
    teams=[Team(opt) for _ in obs]
    zs=[encode(k,o) for o in obs]
    originals=zs[:]
    startups=[[] for _ in obs]
    times=[];scores=[[] for _ in obs]
    partial=[]
    for t in range(400):
        a=time.perf_counter()
        acts=[team.pair(o) for team,o in zip(teams,obs)]
        times.append(time.perf_counter()-a)
        if t<27 and profile:print('STAGE',t,round(times[-1],4),mem(),flush=True)
        for i,(A,B) in enumerate(acts):
            startups[i].append(6*A+B)
            zs[i],d=step(k,zs[i],A,B)
            scores[i].extend([t+1]*d)
        if t==24:partial=[len(team.actions) for team in teams]
        if t<25 or min(partial)<=t+1:
            obs=[decode(k,z,t+1) for z in zs]
        else:
            for o in obs:o['step']=t+1;o['remaining']=399-t
    output={'f':f,'m':m,'spec':spec,'opt':opt,'starts':originals,'path':startups,'orders':scores,'calls':times[:25],'len':partial}
    path.mkdir(exist_ok=True)
    (path/f'{f}_{m}.json').write_text(json.dumps(output))
    print(f'{f} {m} {np.mean(list(map(len,scores))):.2f} {np.mean([s[-1] if s else 0 for s in scores]):.2f} batch0={times[0]:.2f} max={max(times):.2f} total={sum(times):.2f} wall={time.perf_counter()-t0:.2f} memory={mem()} virtual={avail()}',flush=True)
if __name__=='__main__':
    split,n,*fs=sys.argv[1:]
    for f,m in maps(split,int(n),fs or FAM):
        if (D/'records'/f'{f}_{m}.json').exists():continue
        while avail()<1100:time.sleep(8)
        calc(f,m,profile=n=='1')
        clean()
        if mem()[0]>=435:break


