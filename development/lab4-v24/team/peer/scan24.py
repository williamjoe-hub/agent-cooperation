"""Fast evaluation for policies that permanently take over after a detected stall.

The initial exact baseline trace is replayed until divergence. Subsequent
observations always follow the simulated teammate, never the frozen trace.
"""
from bench24 import *
from types import SimpleNamespace
def run(base,var):
    j=base['j'];who=base['who'];n=base['n'];split=var.partition('_')
    path=file(j,who,n,var,0)
    if path.exists():return load(path)
    mod=importlib.import_module(split[0]);mod.MODE=int(split[2]or 0)
    m=base['map']
    k=kitchen(initial(m,0))
    out=dict(base,variant=var,scores=[],traces=[],starts=[])
    dt=0.;t0=time.perf_counter()
    for i in (0,1):
        ss=[15859630+100001*j+397*ix for ix in range(n)]
        ally=peer(j,who,[s+2-i for s in ss],1-i)
        traces=base['traces'][n*i:n*i+n]
        logs=[mod.Log()for _ in range(n)]
        w=[tr[0][:6]for tr in traces]
        p=[[]for _ in ss];start=[400]*n;count=[0]*n
        for t in range(400):
            obs=[decode(k,z,t)for z in w]
            moves=ally(obs)
            tt=time.perf_counter()
            for v,z in enumerate(w):
                l=logs[v]
                action=None
                before=start[v]==400
                if before:
                    rec=traces[v][t]
                    assert rec[:6]==z and rec[7]==moves[v],(who,i,t,z,rec,moves[v])
                if not before or t>0 and not traces[v][t-1][9]:
                    l.baseline=rec[6] if before else None
                    action=mod.response(k,z,i,400-t,l)
                if action is not None:
                    if before:start[v]=t
                    a=int(action)
                else:
                    assert before
                    a=rec[6]
                l.a=a
                b=int(moves[v])
                w[v],r=step(k,z,*((b,a)if i else(a,b)))
                p[v].append(z+(a,b,r,rec[9]if before else 0,max(0,t-start[v]+1)))
                count[v]+=r
            dt+=time.perf_counter()-tt
        out['scores']+=count
        out['traces']+=p
        out['starts']+=start
    out.update(ours=dt,seconds=time.perf_counter()-t0)
    save(path,out)
    return out
if __name__=='__main__':
    split=sys.argv[1]
    variants=sys.argv[2].split(',')
    n=int(sys.argv[3])
    groups=sys.argv[4].split(',')if len(sys.argv)>4 else []
    zero=time.perf_counter()
    for j,who in jobs(split):
        for name in who:
            if groups and group(name) not in groups:continue
            fb=file(j,name,n,os.getenv('REFERENCE','v22'),0)
            if not fb.exists():continue
            base=load(fb)
            for var in variants:
                out=run(base,var)
                print(j,base['map']['family'],name,var,base['scores'],out['scores'],sum(out['scores'])-sum(base['scores']),out['starts'],round(out['ours'],3),round(out['seconds'],2),memory()[-1],round(time.perf_counter()-zero),flush=True)
        purge(True)

