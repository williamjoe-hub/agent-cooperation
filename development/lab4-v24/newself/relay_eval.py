"""Development suite for separated kitchens. Never reuse the frozen holdout."""
from baseline import D,generate,initial,kitchen,choose,seeds,FAM,mem,clean,encode,decode,step
from pair22 import Team,realized
from screen24 import wait_memory
from relay36 import search,realize
from relay_bridge import join
from inspect_routes import get
from time import perf_counter
import json,sys,gc
import numpy as np

def prepare(m,reference):
    if reference:
        r,k,zs,paths=get(m)
        return k,zs,paths,list(map(len,r['orders']))
    root=D/'relay_records'
    root.mkdir(exist_ok=True)
    p=root/f'handoff_{m}.json'
    spec=generate('handoff',m)
    ss=[21408919+947*m+1879*v for v in range(16)]
    obs=[initial(spec,v)for v in ss]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);orig=[encode(k,o)for o in obs]
    if p.is_file():
        row=json.loads(p.read_text())
        assert row['seeds']==ss and row['spec']==spec
        return k,orig,[tuple(tuple(w)for w in v)for v in row['routes']],row['base']
    opt=choose(k.vector,dict(np.load(D.parent/'base/model.npz')))
    teams=[Team(opt)for _ in obs]
    routes=[[]for _ in teams];base=[0]*len(teams)
    zs=orig[:]
    for t in range(400):
        for i,ctrl in enumerate(teams):
            a,b=ctrl.pair(obs[i])
            routes[i].append((a,b))
            zs[i],reward=step(k,zs[i],a,b);base[i]+=reward
            obs[i]=decode(k,zs[i],t+1)
    p.write_text(json.dumps(dict(seeds=ss,spec=spec,routes=routes,base=base)))
    return k,orig,[tuple(v)for v in routes],base

def test(m,reference,configs):
    k,zs,paths,old=prepare(m,reference)
    out=[]
    for options in configs:
        t=perf_counter()
        plans={};bound={}
        for target in sorted(set(x+1 for x in old)):
            plan,eta,n,trim=search(k,target,0,**options)
            plans[target]=plan;bound[target]=[eta,n,trim]
        costs=perf_counter()-t
        changes=[[],[],[],[],[],[]];first=[]
        for i,(z,p,score)in enumerate(zip(zs,paths,old)):
            feed=int(z[1]in k.feed)
            ready=plans[score+1]
            diff=400
            start=None
            for j in range(13):
                if j==2:start=z
                if j in (8,12):
                    q=join(k,z,p[j:],start,ready,400-j,score+1)
                    changes[4+(j==12)].append(int(bool(q)))
                if j in (2,4,5,7):
                    q,count=realize(k,z,feed,ready,400-j)
                    change=max(0,count-score)
                    changes[(2,4,5,7).index(j)].append(change)
                    if change:
                        s=z;actual=0
                        for a,b in q:s,d=step(k,s,a,b);actual+=d
                        assert actual==count,(m,i,j,count,actual)
                        if j==2:diff=next(l+j for l,a in enumerate(q)if a!=p[l+j])
                z,d=step(k,z,*p[j]);assert d==0
            first.append(diff)
        out.append(dict(config=options,changes=changes,first=first,cpu=costs,lower=bound))
    return dict(m=m,base=old,candidates=out)

if __name__=='__main__':
    name=sys.argv[1]
    options=json.loads((D/(name+'.config')).read_text())
    old=sys.argv[2]=='old'
    boards=sorted(int(p.stem.split('_')[-1])for p in (D/'records').glob('handoff*.json'))if old else [147503923+79811*j for j in range(int(sys.argv[2]))]
    dst=D/(name+'.json')
    results=json.loads(dst.read_text()) if dst.exists()else {}
    totals=[[0]*6 for _ in options]
    for m in boards:
        if str(m)not in results:
            wait_memory();clean();gc.collect()
            results[str(m)]=test(m,old,options)
            dst.write_text(json.dumps(results))
        row=results[str(m)]
        for j,v in enumerate(row['candidates']):
            gains=list(map(sum,v['changes']))
            totals[j]=[a+b for a,b in zip(totals[j],gains)]
            print(m,j,sum(row['base'])/16,'delta',gains,'total',totals[j],'first',min(v['first']),round(v['cpu'],3),'rss',mem()[0],flush=True)
