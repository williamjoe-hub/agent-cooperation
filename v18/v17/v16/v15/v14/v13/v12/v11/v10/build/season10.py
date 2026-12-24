"""Alternative schedule for regions with asymmetric access to ingredients."""
from functools import lru_cache
from dynamics import decode
from robust import _view
from core import Controller

@lru_cache(10000)
def reachable(k,s,cells):
    return tuple(x for x in cells if s in k.dist[x])
def closest(k,cells,s):
    return min(reachable(k,s,cells),key=lambda c:k.dist[c][s],default=None)
def assign(a,z,remaining,default,m):
    k=a.k;i=a.i
    if a.acc<10 or min(a.scores)<.135*a.acc or remaining<25:return default
    s,q,h,g,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if m>=60:
        g=a.generic
        if m==61 and g.error>.285:return default
        if m==62 and g.error<.26:return default
        if m==63 and not (min(z[4])<=20):return default
        if m==64 and (min(z[4])<=20):return default
        if m==65 and g.wait>8:return default
        if m==66 and a.acc>12 and min(a.scores)<.23*a.acc:return default
        if m==67 and z[i+2]!=1:return default
        if m==68 and min(z[4])<=20 and max(z[4])>20:return default
        m=40
    if m in (40,41,42,43,44,45):
        if not hasattr(a,'control10'):
            a.control10=Controller(m-40,True,True,0);a.control10.k=k
        return a.control10.act(_view(k,z,400-remaining),i)
    if m==46:
        return a.generic.ctrl.act(decode(k,z,400-remaining),i)
    if h in (5,9):return default
    own=closest(k,k.onions,s)
    his=closest(k,k.onions,q)
    fast=min(k.link[own,p]for p in k.pots)<min(k.link[his,p]for p in k.pots)
    active=[(c,t) for c,t in zip(k.pots,ts)if t<=20]
    need=[(c,t) for c,t in zip(k.pots,ts)if t>20]
    if not need:return default
    if m==31 and fast:return default
    if m==32 and not fast:return default
    if h==3:
        if m in (30,31,32,35):return default
        if m in (36,37,38,39,50,51,52,53):
            goal=min(need,key=lambda p:k.dist[p[0]][s]+5*(p[1]-21))[0]
        else:goal=min(need,key=lambda p:k.dist[p[0]][s]+2.1*(p[1]-21)+k.link[own,p[0]])[0]
    else:
        if not active or m==37:return default
        if g==5 and len(active)==1:return default
        if g==9 and min(ts)<8:return default
        if m==35 and g==1:return default
        t=min(ts)
        plates=closest(k,k.plates+tuple(p for p,v in items if v==5),s)
        threshold=(2 if fast else 13) if m!=34 else (0 if fast else 20)
        if m==36:threshold=(0 if fast else 10)
        if m==38:threshold=(-1 if fast else 20)
        if m==39:threshold=(3 if fast else 8)
        if m==50:threshold=(-1 if fast else 7)
        if m==51:threshold=(0 if fast else 4)
        if m==52:threshold=(-1 if fast else 2)
        if m==53:threshold=(3 if fast else 5)
        if t<=threshold or len(active)>1:goal=plates
        else:goal=closest(k,k.onions+tuple(p for p,v in items if v==3),s)
    if goal is None:return default
    return k.first[goal][s]
