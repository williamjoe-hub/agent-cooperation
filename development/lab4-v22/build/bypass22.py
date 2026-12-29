"""Route around a temporarily occupied cell and replan after the next move."""
from functools import lru_cache
from collections import deque
@lru_cache(50000)
def detour(k,s,block,targets):
    queue=deque([(s,None,1)])
    seen={s}
    while queue:
        p,first,h=queue.popleft()
        if any(k.first[f].get(p)==5 for f in targets):return (5 if first is None else first,h)
        for a,u in enumerate(k.moves[p][:4]):
            if u//4==block or u in seen:continue
            seen.add(u)
            queue.append((u,a if first is None else first,h+1))
    return None,1000

def repair(r,k,z,i,mode):
    s,q,h,y=z[i],z[1-i],z[i+2],z[3-i]
    p=q//4
    if not hasattr(r,'locked'):r.locked=0;r.spot=p;r.wave=0
    r.locked=r.locked+1 if p==r.spot else 0
    r.spot=p
    if r.locked<4 and r.flat<28:return
    if r.error()<.115 or r.n<14:return
    if mode==2 and r.flat<24 and r.overdue<16:return
    if r.locked<5 and r.flat<35 and r.stall<4:return
    ts=z[4]
    if h==9:t=k.goals
    elif h==1:
        if min(ts)<=13 and (y!=5 or r.overdue>=14 or r.held>=18):
            t=tuple(f for f,a in z[5] if a==5)+k.plates
        elif max(ts)>20:
            t=tuple(f for f,a in z[5] if a==3)+k.onions
        else:return
    elif h==3:
        t=tuple(f for f,u in zip(k.pots,ts) if u>20)
        if not t:return
        if ts[0]!=ts[1] and min(ts)>20:
            a,b=detour(k,s,p,(k.pots[ts.index(min(ts))],))
            if a is not None and b<=min(k.dist[x][s]for x in t)+4:return a
    else:
        t=tuple(f for f,u in zip(k.pots,ts) if u<=20)
        if not t:return
    a,dist=detour(k,s,p,t)
    if a is not None:
        if h==5 and a==5 and min(ts)>0:return 4
        return a
    if r.locked>=8 and mode!=3:
        # If another cook is occupying the sole pickup or delivery tile,
        # try approaching from different sides instead of walking into them.
        r.wave+=1
        if r.wave%12>=6:return
        options=[(r.walks.get(u//4,0),a) for a,u in enumerate(k.moves[s][:4]) if u//4!=p and u//4!=s//4]
        if options:return min(options)[1]

