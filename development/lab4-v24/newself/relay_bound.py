"""Offline macro bound for handoff: dual prices for the producer's next pickup.

Restrict consumer jobs to direct shelf->pot or shelf->pot->X. Release
shelf occupancy constraints and allow arbitrary permutations between actors.
The relaxation permits an arbitrary order of produced and retired jobs.
"""
from inspect_routes import get,D
import numpy as np
import time

def geometry(k,closure=False):
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    P=k.pots
    src=(o,b)
    seeds=[(P[0],22,23),(P[1],23,22),(x,23,23)]
    seen={s:i for i,s in enumerate(seeds)}
    edges=[];ptr=[]
    for i,(last,v,w) in enumerate(seeds):
        ptr.append(len(edges))
        for j,q in enumerate((v,w)):
            item=int(q<=20)
            for shelf in k.bridge:
                grab=k.link[last,shelf]
                put=k.link[shelf,P[j]]
                end=grab+put
                if item:
                    end=max(end,q)+k.link[P[j],x]
                    val=23
                    out=x
                else:
                    val=q-1;out=P[j]
                other=v if j else w
                if other<=20:other=max(0,other-end)
                child=(out,other,val)if j else(out,val,other)
                if child not in seen:
                    seen[child]=len(seeds)
                    seeds.append(child)
                edges.append((seen[child],shelf,item,k.link[src[item],shelf],end))
                if closure and 0<other<=20:
                    for t in range(other):
                        q2=(out,t,val)if j else(out,val,t)
                        if q2 not in seen:
                            seen[q2]=len(seeds);seeds.append(q2)
    return seeds,np.asarray(ptr),edges

def calculate(k,zs,target,gran=20):
    assert k.bridge and len(k.pots)==2
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    P=k.pots
    prices={0}
    for c in k.bridge:
        prices.add(k.link[c,b]-k.link[c,o])
    owners=[]
    for z in zs:
        feed=int(z[1]in k.feed)
        s,t=z[feed],z[1-feed]
        prices.add(k.dist[b][s]-k.dist[o][s])
        owners.append((s,t,feed))
    params=[(a,z)for a in range(gran+1) for z in sorted(prices)]
    a,z=np.array(params,dtype=np.int32).T
    d=gran-a
    # For any shelf i, the next trip starts at onion or bowl.
    # Subtract the dual price for a next bowl and credit one for each
    # bowl that must be delivered. For the final shelf no trip is needed.
    ret={c:np.minimum(k.link[c,o],k.link[c,b]-z)for c in k.bridge}
    final=np.minimum.reduce([k.link[c,p]+k.link[p,x]-ret[c] for c in k.bridge for p in P])
    seeds,ptr,edges=geometry(k)
    dst=np.asarray([e[0]for e in edges])
    cost=np.asarray([a*(qty+ret[shelf]+z*item)+d*dt for _,shelf,item,qty,dt in edges])
    front=np.empty((len(zs),2,len(a)),np.int32)
    for i,(s,t,feed) in enumerate(owners):
        begin=np.minimum(k.dist[o][s],k.dist[b][s]-z)
        for j,p in enumerate(P):
            first=np.minimum.reduce([a*(k.link[o,c]+ret[c])+d*(max(k.dist[c][t],k.dist[o][s]+k.link[o,c]+feed)+k.link[c,p])for c in k.bridge])
            front[i,j]=first+a*(begin+final+feed)
    V=np.full((len(seeds),len(a)),10000000,np.int32)
    V[2]=0
    rows=[]
    for step in range(1,4*target):
        V=np.minimum.reduceat(V[dst]+cost,ptr,axis=0)
        if step%4==3:
            val=np.minimum(front[:,0]+V[0],front[:,1]+V[1])
            rows.append(val.max(axis=1)/gran)
    return np.asarray(rows).T,len(seeds),len(edges),len(a)

if __name__=='__main__':
    from baseline import clean
    import sys
    chosen=set(sys.argv[1:])
    for p in sorted((D/'records').glob('handoff*.json')):
        m=p.stem.split('_')[-1]
        if chosen and m not in chosen:continue
        t=time.perf_counter()
        r,k,zs,moves=get(m)
        counts=np.array(list(map(len,r['orders'])))
        times=np.array([x[-1]for x in r['orders']])
        val,n,e,a=calculate(k,zs,counts.max()+3)
        minETA=val[np.arange(len(zs)),counts-1]
        assert np.all(minETA<=times),(m,minETA,times)
        nextETA=val[np.arange(len(zs)),counts]
        bound=(val<=400).sum(axis=1)
        print(m,n,e,a,'old',counts.mean(),'avg time',round(float(times.mean()),2),'min',round(float(minETA.mean()),2),'next',round(float(nextETA.mean()),2),'slack',round(float((times-minETA).mean()),2),'possible',int(np.sum(bound-counts)),round(time.perf_counter()-t,3),flush=True)
        clean()
