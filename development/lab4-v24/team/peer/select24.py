"""Exact selective evaluation of temporary overrides.

A dry run locates the first change. Unaffected episodes are copied verbatim.
For affected episodes we recreate the original Episode instance at the first
deviation from self-play, and assert both actors' actions up to the change.
"""
from bench24 import *
from copy import deepcopy
def find(k,tr,i,mod):
    l=mod.Log()
    for t,r in enumerate(tr):
        if not t or tr[t-1][9]:continue
        l.baseline=r[6]
        a=mod.response(k,r[:6],i,400-t,l)
        if a is not None and getattr(l,'delta',True):return t
        l.a=r[6]
    return 400

def compare(agent,base,variant,run=0):
    j=base['j'];who=base['who'];n=base['n']
    path=file(j,who,n,variant,run)
    if path.exists():return load(path)
    install(variant)
    mod=importlib.import_module(variant.partition('_')[0])
    t0=time.perf_counter()
    m=base['map']
    k=kitchen(initial(m,0))
    starts=[find(k,tr,v//n,mod) for v,tr in enumerate(base['traces'])]
    scores=base['scores'][:]
    traces=base['traces'][:]
    dt=0.;peak=0.;nsteps=0
    for i in range(2):
        offset=i*n
        ids=[v for v in range(n) if starts[offset+v]<400]
        if not ids:continue
        ss=[15859630+100001*j+397*v+run*9867 for v in range(n)]
        agent.reset([s+1+i for s in ss],i)
        ally=peer(j,who,[s+2-i for s in ss],1-i)
        ref=base['traces'][offset:offset+n]
        w=[tr[0][:6]for tr in ref]
        obs=[decode(k,z,0)for z in w]
        e0=[Episode(agent,o)if v in ids else None for v,o in enumerate(obs)]
        pts=[[]for tr in ref]
        for v in ids:scores[offset+v]=0
        for t in range(400):
            bcts=ally(obs)
            tt=time.perf_counter()
            for v in range(n):
                if v not in ids:
                    if t<399:w[v]=ref[v][t+1][:6]
                    continue
                z=w[v];rec=ref[v][t];e=e0[v]
                b=int(bcts[v])
                if e.active:
                    if rec[9]:a=rec[6]
                    else:
                        e.active=False
                        a=e.original_act(obs[v])
                else:a=e.act(obs[v])
                if t<starts[offset+v]:
                    assert rec[:6]==z and a==rec[6] and b==rec[7],(j,who,v,i,t,a,b,rec)
                w[v],r=step(k,z,*((b,a)if i else(a,b)))
                scores[offset+v]+=r
                pts[v].append(z+(a,b,r,int(e.active),getattr(e,'touched',0)))
            d=time.perf_counter()-tt
            dt+=d;peak=max(peak,d);nsteps+=len(ids)
            obs=[decode(k,z,t+1)for z in w]
        for v in ids:traces[offset+v]=pts[v]
    out=dict(base,variant=variant,scores=scores,traces=traces,starts=starts,ours=dt,steps=nsteps,seconds=time.perf_counter()-t0,peak=peak)
    save(path,out)
    return out

if __name__=='__main__':
    split=sys.argv[1]
    variants=sys.argv[2].split(',')
    n=int(sys.argv[3])
    groups=sys.argv[4].split(',')if len(sys.argv)>4 else []
    run=int(sys.argv[5])if len(sys.argv)>5 else 0
    import service22
    service22.load=lambda path:{}
    agent=Agent(S)
    baseline=os.environ.get('REFERENCE','v22')
    zero=time.perf_counter()
    for j,who in jobs(split):
        for name in who:
            if groups and group(name) not in groups:continue
            fb=file(j,name,n,baseline,run)
            if not fb.exists():continue
            base=load(fb)
            for var in variants:
                out=compare(agent,base,var,run)
                print(j,base['map']['family'],name,var,base['scores'],out['scores'],sum(out['scores'])-sum(base['scores']),out['starts'],round(out['ours'],3),round(out['seconds'],2),memory()[-1],round(time.perf_counter()-zero),flush=True)
                if memory()[-1]>375:purge()
        purge(True)

