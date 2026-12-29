"""Give a partner an exit, then take the only available station when it clears."""
from functools import lru_cache
from robust import journeys
from work_rescue import save_path
from collections import deque
@lru_cache(4096)
def routes(k,s,block):
    visited={s}
    q=[(s,())]
    for v,path in q:
        for a,w in enumerate(k.moves[v][:4]):
            if w//4!=block and w not in visited:
                visited.add(w);q.append((w,path+(a,)))
    return dict(q)

def run(r,k,z,i,h,m):
    s,q,x,y,t,items=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    a,b=s//4,q//4
    origin=getattr(r,'door',None)
    if not hasattr(r,'visits'):
        r.visits={};r.spot=None;r.age=0
    if origin is not None:
        c,hand,old=origin
        if hand!=x or x==5 and t[k.pots.index(c)]>20 or x==3 and t[k.pots.index(c)]<=20:
            r.door=None;r.stack.clear();r.spot=None
            return
        if b!=old:
            via=journeys(k,s,b).get(c,())
            if via:
                face,path=min(via,key=lambda e:len(e[1]))
                if len(path)<=min(9,h):
                    if len(path)==1:r.door=None
                    return path[0]
            r.door=None;r.spot=None
            return
    if r.door if hasattr(r,'door') else False:
        dest=r.door[0];r.age+=1
    else:
        if r.static<4 or r.dry<10 or min(r.carry,r.hand)<7:return
        if x==3:targets=[p for p,u in zip(k.pots,t) if u>20]
        elif x==5:targets=[p for p,u in zip(k.pots,t) if u==0]
        elif x==9:targets=k.goals
        else:targets=k.plates if min(t)==0 else k.onions
        if not targets or any(c in journeys(k,s,b)for c in targets):return
        dest=min(targets,key=lambda c:k.dist[c][s])
        if not any(k.dist[dest][v]==1 for v in range(4*b,4*b+4)):return
        r.door=dest,x,b;r.spot=None;r.age=0
    free=routes(k,s,b)
    neighbors=tuple(w//4 for w in k.moves[q][:4]if w//4!=b)
    if not neighbors:return
    if m==70:
        if k.moves[s][k.first[dest][s]]//4==b:return k.first[dest][s]
        return k.first[dest][s]
    duration=12 if m in (71,74)else 6
    if r.spot not in free or r.age%duration==0:
        r.spot=None
        if m in (71,72):
            goal=neighbors[(r.age//duration)%len(neighbors)]
            choices=[v for v in free if v//4==goal]
            if choices:r.spot=min(choices,key=lambda v:len(free[v]))
        if r.spot is None:
            def key(v):
                cost=r.visits.get((b,v),0)
                length=len(free[v])
                return 8*cost+length+(2 if v//4 not in neighbors else 0.)
            r.spot=min(free,key=key)
            r.visits[b,r.spot]=1+r.visits.get((b,r.spot),0)
    path=free[r.spot]
    if path:return path[0]
    if m in (71,72) or m==73 and a in neighbors:return k.first[dest][s]
    return 4

