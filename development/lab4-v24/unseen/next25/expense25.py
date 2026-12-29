"""Full 16-slot rollout against a paired stochastic partner, timing pure inference."""
from pathlib import Path
import argparse, sys, gc, time, os, ctypes, importlib, hashlib, json, math
D = Path(__file__).resolve().parent
U = D.parent
R = U.parent
src = R / 'candidates' / 'delta' / 'src'
S = R / 'base'
T = R / 'team' / 'release'
sys.path[:0] = [str(src), str(D), str(U / 'release'), str(S),str(T)]
import numpy as np
from arena.maps import generate
from pool24 import peer
import dynamics, submission, router24, service22, freight24, united24, lastcall24, ferry24, work13
from dynamics import initial, encode, step, decode
assert Path(submission.__file__).parent == src
assert Path(freight24.__file__).parent == U / 'release'

def memory():
    class PMC(ctypes.Structure):
        _fields_ = [('size',ctypes.c_ulong),('pg',ctypes.c_ulong)] + [(key,ctypes.c_size_t) for key in ['wp','w','pp','p','np','n','ps','psp','b']]
    a=PMC()
    a.size=ctypes.sizeof(a)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),a.size):raise RuntimeError("memory")
    return dict(zip(('peak_ws','ws','peak_commit','commit'),(round(getattr(a,k)/1048576,2)for k in ('wp','w','psp','b'))))

def pack(times,lo,hi):
    speed=np.asarray(times[lo:hi])
    return dict(first=lo,last=hi-1,wall_seconds=round(float(speed[:,0].sum()),3),cpu_seconds=round(float(speed[:,1].sum()),3),
        peak_wall=round(float(speed[:,0].max()),4),peak_wall_step=int(speed[:,0].argmax())+lo,
        peak_cpu=round(float(speed[:,1].max()),4),peak_cpu_step=int(speed[:,1].argmax())+lo,
        p95=round(float(np.percentile(speed[:,0],95)),4),
        calls_over_3s=[int(t)+lo for t in np.nonzero(speed[:,0]>3.)[0]])

def sample(j,role,n,model,partner,full):
    fn = ['open','ring','bottleneck','multiroom'][j%4]
    spec=generate(fn,6052991+1973*j)
    partner=['balanced','delivery','patient'][j%3] if partner=='rule' else partner
    ally=peer(partner)
    seeds=[9035707+299932*j+1999*v for v in range(n)]
    obs=[initial(spec,x)for x in seeds]
    for o in obs[1::2]:o['players'].reverse()
    ally.reset([x+2-role for x in seeds],1-role)
    if model!='delta':
        mod=importlib.import_module(model)
        old=router24.control
        def hook(e,obs,v22):
            if e.surface24 is None and not e.active and not e.k.bridge and e.response.unseen and not ferry24.eligible(e.k):
                return mod.choose(e,obs,lambda e,o:lastcall24.choose(e,o,v22))
            return old(e,obs,v22)
        router24.control=hook
    if os.getenv('LAZY'):
        import lazy25, play19
        service22.load=lazy25.service
        play19.load=lazy25.policy
    if not full:service22.load=lambda path:{}
    start=time.perf_counter()
    agent=submission.Agent(src)
    agent.reset([x+role+1 for x in seeds],role)
    init=time.perf_counter()-start
    times=[];count=[0]*n; started=[400]*n
    data=[]
    tr=hashlib.sha256()
    print('start', j,fn,model,partner,round(init,2),memory(),flush=True)
    for t in range(400):
        begin=time.perf_counter()
        cpu=time.process_time()
        a=agent.act_batch(obs)
        dt=time.perf_counter()-begin
        dc=time.process_time()-cpu
        if not t:
            k=agent.sessions[0].k
            assert all(e.k==k and e.surface24 is None and e.response.unseen for e in agent.sessions)
            zs=[encode(k,o)for o in obs]
            assert not ferry24.eligible(k)
        for v,e in enumerate(agent.sessions):
            if not e.active and started[v]==400:started[v]=t
        times.append((dt,dc))
        busy=sum(e.active for e in agent.sessions)
        touches=sum(getattr(e,'used24',0)for e in agent.sessions)
        data.append([t,round(dt,7),round(dc,7),busy,touches])
        if t%50==0 or dt>.9:
            m=memory()
            print('tick',t,tuple(round(q,3)for q in times[-1]),busy,touches,m,flush=True)
            if m['commit']>900:
                raise MemoryError(m)
        assert len(a)==n and all(type(x)is int and 0<=x<=5 for x in a)
        b=ally.act_batch(obs)
        tr.update(bytes(a)+bytes(b))
        for v,(x,y)in enumerate(zip(a,b)):
            zs[v],r=step(k,zs[v],*((int(y),x)if role else(x,int(y))))
            count[v]+=r
            obs[v]=decode(k,zs[v],t+1)
    stats=dict(j=j,family=fn,seed=6052991+1973*j,role=role,n=n,variant=model,partner=partner,public_table=full,lazy=bool(os.getenv('LAZY')),
               init_seconds=round(init,3),layout_kind=freight24.kind(k),area=work13.area(k),scores=count,trace=tr.hexdigest(),
               memory_MiB=memory(),start_mismatch=started,total=pack(times,0,400),early=pack(times,0,20),post=pack(times,20,400),
               active_steps=[getattr(e,'used24',0)for e in agent.sessions],
               caches={key:getattr(freight24,key).cache_info()._asdict()for key in ('closure','project','search','expand')})
    print(json.dumps(stats),flush=True)
    out=D/'expense'
    out.mkdir(exist_ok=True)
    (out/f'{j}-{role}-{partner}-{model}-{n}-{int(full)}.json').write_text(json.dumps(dict(summary=stats,frames=data)),encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('j',type=int)
    parser.add_argument('partner')
    parser.add_argument('model')
    parser.add_argument('--role',default=0,type=int)
    parser.add_argument('--n',default=16,type=int)
    parser.add_argument('--full',action='store_true')
    o=parser.parse_args()
    sample(o.j,o.role,o.n,o.model,o.partner,o.full)

