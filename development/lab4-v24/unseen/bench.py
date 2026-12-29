"""Paired unseen-layout simulator and inference timer. Requires base and team/release."""
from pathlib import Path
import gc,os,sys,time,importlib,ctypes,pickle,zlib,hashlib
D=Path(__file__).resolve().parent
R=D.parent if (D.parent/"base").is_dir() else D.parents[1]
S=R/'base'
T=R/'team'/'release'
sys.path[:0]=[str(D),str(S),str(T)]
DATA=D/'data'
DATA.mkdir(exist_ok=True)
import numpy as np
from arena.maps import generate
import policy_lib,submission,dynamics,core
from pool24 import peer
from cross import intend
def fast_greedy(k,z,i,name,rng):
    sty=RULES.index(name)
    if rng.random() < (.05,.035,.025)[sty]:return int(rng.integers(0,5))
    a=intend(k,z[i],z[i+2],z[3-i],z[4],z[5],sty)
    if a<0:return int(rng.integers(0,5)) if rng.random()<.15 else 4
    if a<4 and k.moves[z[i]][a]//4==z[1-i]//4:
        return int(rng.integers(0,5)) if rng.random()<(.1 if sty==2 else .25) else 4
    return a
from dynamics import step,encode,decode,initial
from submission import Episode,Agent
from work13 import area
import lastcall24
assert Path(submission.__file__).parent==S
def mem():
    if os.name!='nt':return [0,0]
    class pmc(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('pg',ctypes.c_ulong)]+[(key,ctypes.c_size_t) for key in ['wp','w','pp','p','np','n','ps','psp','b']]
    a=pmc()
    a.cb=ctypes.sizeof(a)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),a.cb)
    return [round(getattr(a,key)/1048576,1) for key in('wp','w','psp','b')]
def free_virtual():
    if os.name!='nt':return 16384
    class MemStat(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint),('load',ctypes.c_uint)]+[(n,ctypes.c_ulonglong)for n in ('physical','availphys','total','available','virt','avvirt','ex')]
    p=MemStat()
    p.size=ctypes.sizeof(p)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(p)):return p.available/1048576
    return 16384
def purge():
    for m in list(sys.modules.values()):
        if m is None or not getattr(m,'__file__',None) or Path(m.__file__).parent not in (S,D,T,D/'release'): continue
        for f in list(vars(m).values()):
            if isinstance(f,type) and getattr(f,'__module__',None)==m.__name__:
                for v in vars(f).values():
                    if isinstance(v,staticmethod):v=v.__func__
                    if hasattr(v,'cache_clear'):v.cache_clear()
            elif hasattr(f,'cache_clear'):f.cache_clear()
    gc.collect()
def write(p,obj):p.write_bytes(zlib.compress(pickle.dumps(obj,protocol=5),1))
def read(p):return pickle.loads(zlib.decompress(p.read_bytes()))
ORIG=Episode.act
def base(e,obs):return lastcall24.choose(e,obs,ORIG)
def install(var):
    if var=='v22':Episode.act=ORIG;return
    def route(e,obs):
        if e.active or not e.response.unseen or e.k.bridge:return ORIG(e,obs)
        return choose(e,obs,base)
    if var=='team':choose=lambda e,obs,old:old(e,obs)
    else:
        name,_,mode=var.partition('-')
        mod=importlib.import_module(name)
        mod.MODE=int(mode or 0)
        choose=mod.choose
    Episode.act=route
FAMS='open ring bottleneck multiroom'.split()
RULES='balanced delivery patient'.split()
BC='mint glow peach quartz tide jasper luna clay'.split()
TEST='delta kiwi bronze lagoon sky scout lilac pilot porter olive drift sienna'.split()
def layout(j):return generate(FAMS[j%4],6052991+1973*j)
def trial(j,name,n,var):return DATA/f'{j}-{name}-{n}-{var}.dat'
def screen(k,tr,mod,i):
    r=mod.History();inactive=False
    for t,x in enumerate(tr):
        if x[9]:continue
        if not inactive:inactive=True;continue
        if mod.attempt(k,x[:6],i,r,400-t) is not None:return True
        r.a=x[6]
    return False
def run(agent,j,name,n,var,force=False):
    p=trial(j,name,n,var)
    if p.exists() and not force:return read(p)
    m=layout(j)
    k=core.kitchen(initial(m,0))
    install(var)
    t0=time.perf_counter()
    ref=trial(j,name,n,os.getenv('REFERENCE','team'))
    replay=read(ref)['traces'] if var!='team' and ref.exists() and not os.getenv('FULL') and not os.getenv('NOREPLAY') else None
    selected=None
    if replay and os.getenv('SCREEN'):
        mod=importlib.import_module(os.getenv('SCREEN_MODULE',var.partition('-')[0]))
        mod.MODE=int(var.partition('-')[2]or 0)
        if hasattr(mod,'attempt'):
            selected=[screen(k,tr,mod,idx//n)for idx,tr in enumerate(replay)]
    scores=[];traces=[];peak=pre=cost=total=0.
    for i in range(2):
        ss=[9035707+299932*j+1999*v for v in range(n)]
        obs=[initial(m,s) for s in ss]
        for o in obs[1::2]:o['players'].reverse()
        if name in ('fixed','adjusted','decisive','broad'):
            ally=train_peer(j,name,[s+2-i for s in ss],1-i)
        else:
            ally=peer(name); ally.reset([s+2-i for s in ss],1-i)
        agent.reset([s+1+i for s in ss],i)
        zlist=[encode(k,o)for o in obs]
        if replay:agent.sessions=[Episode(agent,o) for o in obs]
        tr=[[]for _ in ss];cnt=[0]*n
        for t in range(400):
            tt=time.perf_counter()
            if replay:
                acts=[]
                for v,e in enumerate(agent.sessions):
                    if selected is not None and not selected[i*n+v]:
                        rec=replay[i*n+v][t]
                        assert rec[:6]==zlist[v]
                        e.active=rec[9]
                        e.used24=rec[10]
                        acts.append(rec[6])
                        continue
                    if e.active:
                        rec=replay[i*n+v][t]
                        assert rec[:6]==zlist[v]
                        if rec[9]:a=rec[6]
                        else:
                            e.active=False
                            a=e.original_act(obs[v])
                            assert a==rec[6]
                    else:a=e.act(obs[v])
                    acts.append(a)
            else:
                acts=agent.act_batch(obs)
            dt=time.perf_counter()-tt
            peak=max(peak,dt)
            cost+=dt
            if not t or any(e.active for e in agent.sessions):pre+=dt
            if name in RULES and os.getenv('FAST'):
                bcts=[fast_greedy(k,z,1-i,name,rng)for z,rng in zip(zlist,ally.rng)]
            else:bcts=ally.act_batch(obs)
            for v,z in enumerate(zlist):
                e=agent.sessions[v]
                a,b=int(acts[v]),int(bcts[v])
                zlist[v],r=step(k,z,*((b,a) if i else (a,b)))
                if selected is not None and not selected[i*n+v]:assert (a,b,r)==replay[i*n+v][t][6:9]
                tr[v].append(z+(a,b,r,e.active,getattr(e,'used24',0)))
                cnt[v]+=r
                obs[v]=decode(k,zlist[v],t+1)
        scores.extend(cnt);traces.extend(tr)
    out=dict(j=j,name=name,n=n,var=var,m=m,scores=scores,traces=traces,elapsed=time.perf_counter()-t0,pre=pre,cost=cost,peak=peak)
    write(p,out)
    return out
def train_peer(j,name,seeds,i):
    import fixed,adjust
    folder=D/'actors'
    folder.mkdir(exist_ok=True)
    fixed.D=adjust.D=folder
    m=layout(j)
    fixed.W=(72,88,64,96)[j%4]
    fixed.N=17+(j*5)%10
    fixed.EPOCHS=18+(j*3)%7
    adjust.N=12+(j*3)%5
    adjust.UPDATES=8+(j*2)%5
    if not (folder/f'map{j}.json').exists():fixed.train(j,104683,m)
    if name=='adjusted' and not (folder/f'rl{j}.json').exists():adjust.fit(j,130127,m)
    return fixed.Fixed(name,j,seeds,i)
def agent():
    with open(S/'oj.zip','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
    if not os.getenv('FULL'):
        import service22
        service22.load=lambda p:{}
    return Agent(S)
def main():
    model=agent()
    print('init',mem(),flush=True)
    start=time.perf_counter()
    for j in range(*map(int,sys.argv[1].split(':'))):
        for group in sys.argv[2].split(','):
            opts={'rule':[RULES[j%3]],'all':RULES,'bc':[BC[(j+j//8*3)%len(BC)]],'test':[TEST[(j+j//12*5)%len(TEST)]]}.get(group,[group])
            for name in opts:
                for var in sys.argv[4].split(','):
                    if free_virtual()<1100:
                        purge()
                        while free_virtual()<1100:time.sleep(10)
                    out=run(model,j,name,int(sys.argv[3]),var,force=bool(os.getenv('FORCE')))
                    print(j,out['m']['family'],name,var,out['scores'],[q[-1][-1]for q in out['traces']],*(round(out[k],3)for k in ('elapsed','cost','pre','peak')),mem(),round(time.perf_counter()-start),flush=True)
                    if mem()[-1]>320:purge()
        purge()
if __name__=='__main__':main()
