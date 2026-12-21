"""Give a blocked partner a short, committed route through a narrow room."""
from functools import lru_cache
from rooms11 import divided
from cross import predict
from dynamics import step


@lru_cache(8192)
def _bay(k, s, q, target):
    # Reserve the first corridor of the other cook's current trip.
    occupied = {q >> 2}
    for _ in range(12):
        m = k.first[target][q]
        if m == 5:
            break
        q = k.moves[q][m]
        occupied.add(q >> 2)
    if s >> 2 not in occupied:
        return ()
    queue = [(s, ())]
    seen = {s >> 2}
    for p, path in queue:
        if len(path) >= 6:
            break
        for m, nxt in enumerate(k.moves[p][:4]):
            if nxt >> 2 in seen:
                continue
            seen.add(nxt >> 2)
            if nxt >> 2 not in occupied:
                return path + (m,4,4)
            if k.dist[target][nxt] < k.dist[target][p]:
                queue.append((nxt,path+(m,)))
    return ()


def _move(a, z, rem):
    i=a.i
    j=1-i
    k=a.k
    s,q,h,v,ts,it=z[i],z[j],z[i+2],z[j+2],z[4],z[5]
    if not hasattr(a,'bay_prev'):
        a.bay_prev=None
        a.bay_seq=[]
        a.bay_until=401
        a.bay_wait=0
    old=a.bay_prev
    a.bay_prev=z
    same=old is not None and old[0]//4==z[0]//4 and old[1]//4==z[1]//4 and old[2:]==z[2:]
    a.bay_wait=a.bay_wait+1 if same else 0
    if a.bay_seq:
        pos,m=a.bay_seq.pop()
        if s==pos and q//4!=k.moves[s][m]//4 and old[2:]==z[2:]:
            return m
        a.bay_seq.clear()
    if a.bay_wait<4 or rem>a.bay_until or h==9 or rem<=25:
        return None
    if not any(n//4==q//4 for n in k.moves[s][:4]):
        return None
    if v==9:targets=k.goals
    elif v==3:targets=[p for p,t in zip(k.pots,ts) if t>20]
    elif v==5:targets=[p for p,t in zip(k.pots,ts) if t<=20]
    elif min(ts)<=20 and h!=5:targets=k.plates+tuple(c for c,x in it if x==5)
    else:targets=k.onions+tuple(c for c,x in it if x==3)
    if not targets:return None
    path=_bay(k,s,q,min(targets,key=lambda c:k.dist[c][q]))
    if not path:return None
    a.bay_until=rem-len(path)-5
    for m in path:
        a.bay_seq.append((s,m))
        s=k.moves[s][m]
    a.bay_seq.reverse()
    return a.bay_seq.pop()[1]


def propose(a, z, rem):
    if not divided(a.k):
        return None
    move=_move(a,z,rem)
    if move is None:return None
    g,i,j=a.generic,a.i,1-a.i
    g.observe(z)
    if a.prev is not None:
        a.acc=.992*a.acc+1
        for m in range(3):
            b=predict(a.k,a.prev,j,m)
            u,_=step(a.k,a.prev,*((b,a.last) if i else (a.last,b)))
            a.scores[m]=.992*a.scores[m]+int(z[j]!=u[j] or z[2+j]!=u[2+j])
    a.prev=z
    a.last=g.last=move
    g.plan.clear();g.solo.clear();a.reference.prev=None;a.reference.plan.clear();a.bridge.clear()
    return move
