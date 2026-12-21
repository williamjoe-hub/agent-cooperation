"""Estimate the teammate's time to a plate and plan shared service around that job."""
from functools import lru_cache
from core import PROFILES
from dynamics import step
from cross import serve,retreat
from robust import Planner

@lru_cache(65536)
def anticipate(k,z,j,model):
    s,q,h,g,ts,loose=z[j],z[1-j],z[j+2],z[3-j],z[4],z[5]
    d=k.dist
    need=[p for p,t in zip(k.pots,ts) if t>20]
    busy=[p for p,t in zip(k.pots,ts) if t<=20]
    time=dict(zip(k.pots,ts))
    threshold,bias,progress=PROFILES[model]
    if h==9:dest=min(k.goals,key=lambda c:d[c].get(s,1000))
    elif h==3 and need:dest=min(need,key=lambda p:d[p][s]+progress*(time[p]-21)+bias*k.pot_cost[p])
    elif h==5 and busy:
        dest=min(busy,key=lambda p:max(time[p]+1,d[p][s])+.1*time[p])
        if time[dest] and k.first[dest][s]==5:return 4
    elif h==5 or h==3 and g not in (1,5):
        dest=min((c for c in k.counters if c not in dict(loose)),key=lambda c:d[c].get(s,1000),default=None)
    elif h==3:
        dest=min(busy,key=lambda p:time[p]+.5*d[p][s])
        if d[dest][s]<=3:return 4
    else:
        dest=None
        has=int(g==5)
        cand=[]
        if len(busy)>has:
            eta=min(ts)
            p=k.pots[ts.index(eta)]
            for c in k.plates+tuple(c for c,v in loose if v==5):
                for order,pose in enumerate((q,s)):
                    if not order and g!=1:continue
                    dt=d[c].get(pose,1000)+k.link[c,p]
                    if eta==0 or not need or threshold>=0 and eta<=dt+threshold:cand.append((dt,order,c))
            if cand:
                _,us,c=min(cand)
                if us:dest=c
                elif len(busy)>1 and not has and max(ts)<=7:
                    dest=min((v for v in cand if v[1]),default=(0,0,None))[2]
        if dest is None and (need or has or cand):
            dest=min(k.onions+tuple(c for c,v in loose if v==3),key=lambda c:d[c].get(s,1000)+.45*min(k.link[c,p] for p in need or busy),default=None)
    return k.first[dest][s] if dest is not None and s in d[dest] else 4


