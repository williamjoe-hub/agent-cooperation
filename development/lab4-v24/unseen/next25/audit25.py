"""Independent checks of simulated observations, teammate actions and response hooks."""
from paired25 import *
from bench import S,T
import zipfile
import united24,station24,freight24,policy_lib,work13
from types import SimpleNamespace
from collections import Counter

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def package():
    z=S/'oj.zip'
    assert digest(z)=='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
    with zipfile.ZipFile(z) as f:
        entries=[n for n in f.namelist()if not n.endswith('/')]
        for name in entries:
            assert name==Path(name).name and f.read(name)==(S/name).read_bytes(),name
    files=['united24.py','station24.py','freight24.py']
    for n in files:assert digest(U/n)==digest(U/'release'/n)
    return dict(v22=digest(z),checked_files=len(entries),release={n:digest(U/n)for n in files},team={n:digest(T/n)for n in ('lastcall24.py','crossing24.py')})

def verify(d):
    j,name,n,var=d['j'],d['name'],d['n'],d['var']
    spec=layout(j)
    assert spec==d['m']
    k=core.kitchen(initial(spec,0))
    c=Counter()
    for i in range(2):
        seeds=[9035707+299932*j+1999*v for v in range(n)]
        obs=[initial(spec,s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        zs=[encode(k,o)for o in obs]
        if name in ('fixed','adjusted','broad','decisive'):
            ally=train_peer(j,name,[x+2-i for x in seeds],1-i)
        else:
            ally=peer(name);ally.reset([x+2-i for x in seeds],1-i)
        hooks=[]
        active=[True]*n
        for v in range(n):
            hooks.append(SimpleNamespace(k=k,role=i,exchange=[],response=SimpleNamespace(reset_motion=lambda:None,generic=SimpleNamespace(),reference=None)))
        totals=[0]*n
        for t in range(400):
            b=ally.act_batch(obs)
            for v,y in enumerate(b):
                e=hooks[v]
                row=d['traces'][i*n+v][t]
                s=zs[v]
                assert row[:6]==s and row[7]==y,(j,name,var,i,v,t,row,s,y)
                assert encode(k,obs[v])==s
                x=row[6]
                assert type(x)is int and 0<=x<6
                if not active[v] and var not in ('v22','team'):
                    mod=var.partition('-')[0]
                    if mod=='united24':handler=united24.choose
                    elif mod=='freight24':handler=freight24.choose
                    else:
                        m=importlib.import_module(mod)
                        m.MODE=int(var.partition('-')[2]or 0)
                        handler=m.choose
                    a=handler(e,obs[v],lambda e,o:x)
                    assert a==x,(j,name,var,i,v,t,a,x)
                    c['route_calls']+=1
                assert getattr(e,'used24',0)==row[10],(j,name,var,i,v,t,getattr(e,'used24',0),row[10])
                assert active[v] or not row[9]
                active[v]=row[9]
                zs[v],val=step(k,s,*((int(y),x)if i else(x,int(y))))
                assert val==row[8]
                totals[v]+=val
                obs[v]=decode(k,zs[v],t+1)
                c['frames']+=1
        assert totals==d['scores'][i*n:i*n+n]
        c['episodes']+=n
        c['orders']+=sum(totals)
        c['overrides']+=sum(getattr(e,'used24',0)for e in hooks)
    c['cases']+=1
    return c
if __name__=='__main__':
    where,groups,variants=sys.argv[1:4]
    summary=package()
    print(summary,flush=True)
    counters={v:Counter()for v in variants.split(',')}
    start=time.perf_counter()
    for j in ranges(where):
        for group in groups.split(','):
            name=name_for(j,group)
            for v in counters:
                result=verify(load(j,name,2,v))
                counters[v].update(result)
        print(j,mem(),round(time.perf_counter()-start,2),counters,flush=True)
        if free_virtual()<1200 or mem()[-1]>340 or j%4==3:purge()
    stamp='-'.join([where,groups,variants]).replace(':','_').replace(',','_')
    summary.update(where=where,groups=groups,checked=counters)
    (D/f'audit-{stamp}.json').write_text(json.dumps(summary,indent=2),encoding='utf8')

