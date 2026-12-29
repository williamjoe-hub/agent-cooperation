"""Paired, 400-step local handoff tests with both start orders and both actor roles."""
from pathlib import Path
import sys,os,hashlib,time,json,gzip
import numpy as np
D=Path(__file__).parent.resolve()
R=D.parent
V=R/"base"
P=R.parent
V22=P/"lab4-v22" if not (R/"v22").exists() else R/"v22"
sys.path[:0]=[str(D),str(V),str(V22/"build")]
from submission import Agent,Episode
import submission
from dynamics import encode,decode,initial,step
from core import kitchen
from lab22 import peer as panel,public,generate,P12,read,save
sys.path.insert(0,str(P12/"build/drift12"))
import fixed
assert Path(sys.modules["submission"].__file__).resolve().parent==V
BASE="7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049"
def digest(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def newagent(lean=True):
    assert digest(V/"oj.zip")==BASE
    if not lean:return Agent(V)
    # Maps 2/3/8 and separated handoffs cannot enter the large public 2022/19 tables.
    for f,tag in [("actors19","layout"),("service22","map")]:
        with np.load(V/(f+".npz"),allow_pickle=False)as w:
            for m in (2,3,8):assert tag+str(m) not in w.files
    load19=submission.play19.load;load22=submission.service22.load
    submission.play19.load=lambda _:{};submission.service22.load=lambda _: {}
    try:return Agent(V)
    finally:submission.play19.load=load19;submission.service22.load=load22
def partner(name,m,seeds,role):
    if name.startswith("pg") or name.startswith("fixed"):
        prefix="pg"if name.startswith("pg")else"fixed"
        version=int(name[len(prefix):])
        choices=[P/f"lab4-v{version}",P/f"lab4-v{version}-r"]
        fixed.D=next(p/"build/validation" for p in choices if (p/"build/validation"/f"rl{m}.npz").exists())
        return fixed.Fixed("adjusted"if prefix=="pg"else"fixed",int(m),seeds,role)
    a=panel(name)
    a.reset(seeds,role)
    return a
dev=["tide","glow","mint","lagoon","lime","quartz","peach","sous","kiwi","bronze","delta","oak"]
val=["apricot","jasper","indigo","sky","birch","rose","steel","pine","sienna","scout","fjord","porter"]
rules=["balanced","delivery","patient"]
cold=["cargo","weave","coop","clay","neural","lilac","olive","flint","pilot","coral","moss","clerk"]
groups=dict(dev=dev,val=val,cold=cold,rules=rules,pg=["pg"+str(i)for i in (13,15,17,19,21)],pgval=["pg"+str(i)for i in (14,16,18,20,22)],fixed=["fixed"+str(i)for i in (13,15,17,19,21)],speed=["tide","glow","mint","pg13","pg21","balanced"])
def map_for(m):return public()[int(m)] if m.isdigit()else generate("handoff",int(m[1:]))
old=Episode.act
def play(m,partner_name,n,seed,policy=None,save_trace=True,agent=None,echo=True):
    start=time.perf_counter()
    spec=map_for(m);a=agent or newagent();k=kitchen(initial(spec,1))
    assert k.bridge or m=='3'
    def act(e,o):
        if e.active:return old(e,o)
        return policy(e,o,old)
    Episode.act=act if policy else old
    traces=[]; rows=[]
    for i in (0,1):
        seeds=[seed+7133*l for l in range(n)]
        a.reset([s+1+i for s in seeds],i)
        b=partner(partner_name,m,[s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for o in obs[1::2]:o["players"].reverse()
        z=[encode(k,o)for o in obs]
        logs=[[]for _ in seeds];counts=[0]*n;active=[0]*n
        left=[(state[i]//4)%k.w<k.w//2 for state in z]
        for t in range(400):
            x,y=a.act_batch(obs),b.act_batch(obs)
            if i:x,y=y,x
            for j,q in enumerate(z):
                on=a.sessions[j].active
                if on:active[j]=t+1
                if save_trace:logs[j].append(q+(int(x[j]),int(y[j]),int(on)))
                z[j],inc=step(k,q,x[j],y[j]);counts[j]+=inc
                obs[j]=decode(k,z[j],t+1)
        for j,q in enumerate(logs):
            rows.append(dict(role=i,slot=j,left=left[j],active=active[j],score=counts[j]))
            traces.append(q)
    out=dict(m=m,map=spec,peer=partner_name,n=n,seed=seed,runs=rows)
    if save_trace:out["traces"]=traces
    if echo:print(m,partner_name,[sum(r["score"]for r in rows if r['left']==b)for b in [True,False]],round(time.perf_counter()-start,2),flush=True)
    return out
def cache(m,p,n,seed):
    return D/"cache"/f'{m}-{p}-{n}-{seed}.json.gz'
def cached(m,p,n,seed,a,trace=False):
    file=cache(m,p,n,seed)
    if file.exists():
        with gzip.open(file,"rt")as h:out=json.load(h)
        assert out["base"]==BASE
        if not trace:out.pop("traces",None)
        return out
    x=play(m,p,n,seed,None,True,a)
    x["base"]=BASE
    file.parent.mkdir(exist_ok=True)
    with gzip.open(file,"wt",compresslevel=1)as f:json.dump(x,f,separators=(',',':'),default=int)
    if not trace:x.pop('traces')
    return x
def jobs(g,m,n):
    offset=8920183+1933*list(groups).index(g)
    names=groups[g]
    for j,name in enumerate(names):
        layout=('h'+str(offset+j)) if m=='h' else m
        yield layout,name,n,offset*91+37*j
if __name__=='__main__':
    a=newagent()
    for m in sys.argv[1].split(","):
        for g in sys.argv[2].split(","):
            results=[cached(*j,a)for j in jobs(g,m,int(sys.argv[3]))]
            s=np.array([[sum(r['score']for r in t['runs']if r['left']==v)for v in [True,False]]for t in results])
            print(m,g,s.sum(0),s.mean(0)/int(sys.argv[3]),flush=True)

