"""Counter proposals estimated from geometry by a layout-level value model."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import orchardplan30 as generate
from selfanchor26 import programs,first_plan
def candidates(k):
    choices=generate.possibilities(k)
    old=first_plan(k)
    return list(dict.fromkeys(choices+[tuple(sorted(row[1])) for row in programs(k)]+([] if old is None else [old[0]])))
def features(k,opts):
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    pots=sorted(k.pots,key=lambda p:(k.link[o,p]*3+k.link[b,p]+k.link[p,x],k.link[o,p],p))
    faces={c:tuple(s for s,d in k.dist[c].items()if d==1)for c in (o,b,x,*pots,*k.counters)}
    common=[len(k.floor),k.ring,sum(len(faces[c])>1 for c in k.counters),
            sum(len(faces[c])for c in (o,b,x,*pots)),k.link[o,b],k.link[x,o],k.link[x,b],k.link[tuple(pots)]]
    measure={}
    def dist(u,c):return min(k.dist[u][s] for s in faces[c])
    for a,p in enumerate(pots):
        j=pots[1-a]
        common+=[k.link[o,p],k.link[b,p],k.link[p,x],len(faces[p]),
                3*(k.link[o,p]+k.link[p,o])+k.link[p,b]+k.link[b,p]+k.link[p,x]+k.link[x,o]]
        for h,(u,v) in enumerate(((o,p),(b,p),(p,x)),1):
            codes={}
            for c in k.counters:
                if not faces[c]:continue
                l,r=k.link[u,c],k.link[c,v];d=k.link[u,v];ret=k.link[v,u]
                s,w=dist(u,c),dist(v,c)
                charged=l+r-d
                cost=charged+s+w-ret
                shared=not any(k.dist[u][f]==s and k.dist[v][f]==w for f in faces[c])
                # A counter may separate the two loaded legs while also
                # shortening the return to the next supply or the next pot.
                flex=min(dist(n,c)+l-k.link[n,u]-d+dist(m,c)+r-k.link[v,m]
                         for n in (o,b,x,p,j) if u!=n
                         for m in (o,b,x,p,j)if m!=v)
                codes[c]=[l,r,s,w,charged,cost,abs(l+s-r-w),max(l+s,r+w),shared,
                    len(faces[c]),dist(o,c),dist(b,c),dist(x,c),dist(j,c),flex,
                    dist(j,c)+l-k.link[j,u] if j!=u else 0,
                    w+r-2*d,s+l-2*d,
                    max(l+s,r+w)+.17*(l+r)+.22*dist(j if h<3 else b,c)-.24*shared,
                    cost+.28*(l+r)+.30*abs(s-w)+.23*dist(j if h<3 else b,c)-.32*shared]
            if codes:
                base=np.asarray(list(codes.values()),'f')
                ranks=base[:,[4,5,7,14,18,19]].min(0)
                for c,line in codes.items():line.extend((np.array(line)[[4,5,7,14,18,19]]-ranks).tolist())
            measure[h,p]=codes
    rows=[]
    for opts0 in opts:
        arm=[[c for c,m in opts0 if m&(1<<q)]for q in (1,2,3)]
        counts=list(map(len,arm))
        row=common+[len(opts0),sum(counts),*counts,sum(len(faces[c]) for c,m in opts0),
                    sum(len(faces[c])*int(m).bit_count() for c,m in opts0)]
        for a,p in enumerate(pots):
            for h,cells in enumerate(arm,1):
                part=[measure[h,p][c]for c in cells if c in measure[h,p]]
                if not part:row+=[0]*26
                elif len(part)==1:row+=part[0]
                else:row.extend(map(min,zip(*part)))
        for y,z in [(0,1),(0,2),(1,2)]:
            pairs=[(c,d)for c in arm[y]for d in arm[z]]
            row.extend([any(c==d for c,d in pairs),
                        min((k.link[c,d]for c,d in pairs if c!=d),default=0),
                        max((k.link[c,d]for c,d in pairs if c!=d),default=0)])
        rows.append(row)
    return np.asarray(rows,'f')
@lru_cache(3)
def params(label):
    with np.load(Path(__file__).parent/f'grocer30_{label}.npz',allow_pickle=False)as f:return {k:f[k] for k in f}
def inference(x,z):
    h=np.clip((x-z['mean'])*z['norm'],-5,5)
    h=np.tanh(h@z['a']+z['u']);h=np.tanh(h@z['b']+z['v'])
    return (h@z['c']+z['w']).mean(axis=0)
def choose(k,label,mode):
    opts=candidates(k)
    x=features(k,opts)
    y=inference(x,params(label))
    rating=y[:,0]+.28*y[:,1]+.04*y[:,2]
    size=np.exp(y[:,3])
    limit=(226,309,390,165)[mode%4]
    rating-=.0021*np.maximum(0.,size-.89*limit)+.00009*size
    scores=np.argsort(-rating,kind='stable')
    faces={c:sum(d==1 for d in k.dist[c].values()) for c in (*k.counters,*k.onions,*k.plates,*k.goals,*k.pots)}
    base=len(k.floor)+sum(faces[c]for c in (*k.onions,*k.plates,*k.goals,*k.pots))
    for key in scores:
        item=opts[key]
        if item and all(faces[c] for c,m in item)and base+sum(faces[c]for c,m in item)<=64:
            return item,limit*1000
    return None


from sparse26 import Flow
from dynamics import encode
@lru_cache(1)
def network(k,label,mode):
    if k.bridge or len(k.pots)!=2 or len(k.onions)!=1 or len(k.plates)!=1 or len(k.goals)!=1 or not k.counters:return None
    if len(k.floor)>53 or any(c not in k.dist for c in k.counters):return None
    plan=choose(k,label,mode)
    if not plan:return None
    item,cap=plan
    return Flow(k,item,2,2,23,2,0,cap)
def enhance(team,o,action,label,mode):
    t=o['step']
    if not getattr(team,'future',None):return action
    if t==13:network.cache_clear()
    if t<2 or t>12 or len(team.actions)<=t or getattr(team,'priced30',False):return action
    net=network(team.k,label,mode)
    if net is None or net.failed:return action
    if not net.ready:
        end=min(net.cap,(t-1)*52200)
        if not net.closed and end>len(net.rank):net.expand(end-len(net.rank))
        if not net.closed or net.failed:return action
        if net.table is None:net.prepare()
        first=max(2,(len(net.rank)+52199)//52200+1)
        goal=31 if t==12 else min(31,max(0,4+(t-first)*9))
        if net.solved<goal:net.solve(goal-net.solved)
    if net.ready:
        team.priced30=True
        old=team.actions[t:]
        path=net.improve(encode(team.k,o),old,400-t,team.option)
        if old is not path:
            team.actions=team.actions[:t]+path
            return list(path[0])
    return action

