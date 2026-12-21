from functools import lru_cache
from team import _route

@lru_cache(16)
def walls(k):
    return tuple(c for c in k.counters if sum(d==1 for d in k.dist[c].values())>=2)

@lru_cache(12500)
def trade(k,s,t,h):
    # Give up possession if both cooks can reach opposite sides of a shelf
    # before an immediate solo delivery, including a one-step pickup lag.
    direct=k.goals if h==9 else k.pots
    best=[]
    for c in walls(k):
        lag=0
        ds=k.dist[c]
        meet=max(ds[s],ds[t])
        if meet>9:continue
        a,b=_route(k,s,c,meet-1),_route(k,t,c,meet-1)
        if a[-1][1]//4==b[-1][1]//4:continue
        benefit=max(k.dist[p][s]-meet-k.dist[p][b[-1][1]] for p in direct)
        if benefit < -2:continue
        prev=s//4,t//4
        for (_,x),(_,y) in zip(a,b):
            q=x//4,y//4
            if q[0]==q[1] or q==prev[::-1]:break
            prev=q
        else:
            best.append((benefit,-meet,x,y,tuple((u,v) for (u,_),(v,_) in zip(a,b))))
    return sorted(best,reverse=True)[:1]

def swaps(k,z):
    s,t,a,b,pots,items=z
    if items or (a==1)==(b==1):return
    if a==1:
        for _,d,x,y,p in trade(k,t,s,b):
            nextp=tuple(max(0,n+d-1) if n<=20 else n for n in pots)
            yield (y,x,b,1,nextp,()),0,tuple((v,u) for u,v in p)+((5,4),)
    else:
        for _,d,x,y,p in trade(k,s,t,a):
            nextp=tuple(max(0,n+d) if n<=20 else n for n in pots)
            yield (x,y,1,a,nextp,()),0,p
