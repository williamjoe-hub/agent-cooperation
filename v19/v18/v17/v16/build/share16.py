"""Select an intermediate workstation with distinct reachable faces, with timeout and retrieval."""
from functools import lru_cache
from dynamics import encode
from switch14 import Match
from transfer8 import walls
from swarmteam import walk
@lru_cache(16384)
def meeting(k,s,q,f):
    left,l=walk(k,s,f)
    right,r=walk(k,q,f)
    if l//4==r//4:return None
    return len(left),len(right),l,r
@lru_cache(32768)
def look(k,s,q,ts,typ,variant):
    choices=[]
    src=k.onions if typ==3 else k.plates
    back=min(k.dist[o][q] for o in src)
    options=[(p,u)for p,u in zip(k.pots,ts) if (u>20)==(typ==3)]
    if not options:return
    def price(u):return (u-21)*3 if typ==3 else u*.28
    best=min(k.dist[p][s]+price(u) for p,u in options)
    for c in walls(k):
        ds=k.dist[c][s]
        if ds>6 or ds>=best:continue
        paths=meeting(k,s,q,c)
        if not paths:continue
        a,b,l,r=paths
        if b>a+4 or b>7:continue
        if b>back or b==back and a>1:continue
        walkback=min(k.dist[o][l]for o in src)
        end=min(k.dist[p][r]+price(u) for p,u in options)
        gain=best+back-a-b-walkback-end
        margin=best-max(a,b)-end
        if margin<(-2 if variant in (1,3)else -4):continue
        if gain<(3 if variant in (1,3) else -1):continue
        choices.append((gain+.7*margin-.5*a-.4*b,-a,c))
    return max(choices)[-1] if choices else None
def try_pass(r,k,z,i,m):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if not hasattr(r,'saved'):
        r.saved=r.miss=r.block_until=0
        r.offered=r.takeback=None
    if r.offered:
        u,f,item=r.offered
        if it.get(f)!=item:
            if x==1:r.saved+=1
            r.offered=None
        elif r.n-u>=(7 if m<=2 else 12):
            r.offered=None;r.miss+=1;r.block_until=r.n+60
            if x==1:r.takeback=f
    if r.takeback is not None:
        if x!=1 or r.takeback not in it:r.takeback=None
        else:return k.first[r.takeback][s]
    if r.miss>=2 or r.n<r.block_until:return
    if x==1 and r.offered and r.n-r.offered[0]<=4:
        if max(t)>20 and r.offered[2]==3:
            goal=min(k.onions,key=lambda p:k.dist[p][s])
            return k.first[goal][s]
    if r.offered or y!=1 or len(it)>1:return
    if x==3:
        if min(t)<=15 and m<=2 or max(t)<=20:return
    elif x!=5 or m<=2 or min(t)>20:return
    f=look(k,s,q,t,x,m)
    if f is None or f in it:return
    a=k.first[f][s]
    if a==5:r.offered=(r.n,f,x)
    if k.moves[s][a]//4!=q//4:return a
def relay(e,obs,m,old):
    if not hasattr(e,'share16'):e.share16=Match()
    k,i=e.k,e.role
    r=e.share16
    z=encode(k,obs)
    r.update(k,z,i)
    a=None
    if r.n>=9 and r.error()>.17 and obs['remaining']>23:
        a=try_pass(r,k,z,i,m)
    if a is None:
        if r.mode:e.response.reset_motion();r.mode=False
        return r.sent(old(e,obs))
    r.mode=True
    return r.sent(a)

