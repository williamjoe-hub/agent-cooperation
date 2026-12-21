"""Finite-horizon planning for two cooks at interaction events."""
from functools import lru_cache
from operator import itemgetter
from team import _segment, _choices
from dynamics import step
import numpy as np

@lru_cache(3)
def geometry(k):
    # Any orientation is equivalent when there is no object to interact with.
    offsets=(-k.w,k.w,1,-1)
    canon={}
    cells=set(k.onions+k.plates+k.pots+k.goals)
    cells.update(c for c in k.counters if sum(d==1 for d in k.dist[c].values())>1)
    for cell in k.floor:
        missing=[p for p in range(4*cell,4*cell+4) if cell+offsets[p%4] not in cells]
        for p in range(4*cell,4*cell+4):
            canon[p]=missing[0] if p in missing else p
    return canon

from contacts import swaps
def edges(k,z):
    yield from swaps(k,z)
    s,t,a,b,pots,items=z
    for u,r,p in _choices(k,z):
        if not u[5]:
            yield u,r,p
    if items:return
    special=[]
    if min(pots)<=20:
        # Wait with an onion for an imminent pickup, even if another pot is open.
        def reach(pos,inv,peer):
            if inv==1:
                out=[(k.onions[0],0)]
                if peer!=5:out.append((k.plates[0],0))
                return out
            if inv==3:return [(p,0) if v>20 else (p,30) for p,v in zip(k.pots,pots)]
            if inv==5:return [(p,v) for p,v in zip(k.pots,pots) if v<=20]
            return [(k.goals[0],0)]
        if a==3 or b==3 or a==b==1 or min(pots)<=5 and (a==1 or b==1):
            for x,rx in reach(s,a,b):
                for y,ry in reach(t,b,a):
                    if rx==ry==30:continue
                    if rx==30 or ry==30 or x==y==k.onions[0]:
                        if x==y and ry==30 and a==5:
                            ry=max(rx,k.dist[x][s]-1)
                        special.append((x,y,rx,ry))
    if max(pots)==22 and (a==1 and b==3 or b==1 and a==3):
        for p,v in zip(k.pots,pots):
            if v==22:
                special.append((k.plates[0],p,0,0) if a==1 else (p,k.plates[0],0,0))
    for x,y,rx,ry in special:
        seg=_segment(k,s,t,x,y,rx,ry)
        if not seg:continue
        path,u,v=seg
        m=len(path)
        timers=tuple(max(0,r-m+1) if r<=20 else r for r in pots)
        nxt,inc=step(k,(u,v,a,b,timers,items),*(5 if h==5 else 4 for h in path[-1]))
        if nxt[2:4]!=(a,b):yield nxt,inc,path

@lru_cache(3)
def graph(k,cap):
    canon=geometry(k)
    o=k.onions[0]
    src=next(iter(k.dist[o]))
    seen=set()
    nodes=[]
    for q in k.dist[o]:
        if q//4!=src//4 and q//4 not in seen:
            seen.add(q//4)
            nodes.append((canon[src],canon[q],1,1,(23,23),()))
    ids={z:i for i,z in enumerate(nodes)}
    targets=[];ptr=[];links=[]
    for i,z in enumerate(nodes):
        if i>=cap:break
        ptr.append(len(links))
        used=set()
        for nxt,n,path in edges(k,z):
            if nxt in used:continue
            used.add(nxt)
            child=(canon[nxt[0]],canon[nxt[1]])+nxt[2:]
            j=ids.get(child)
            if j is None:
                j=ids[child]=len(nodes)
                nodes.append(child)
            links.append((j,n,path))
            targets.append((i,j,n,len(path)))
        if ptr[-1]==len(links):
            links.append((i,0,()))
            targets.append((i,i,0,900))
    first=np.asarray(ptr)
    src,dst,r,d=np.asarray(targets,dtype=np.int32).T
    end=len(first)
    n=len(nodes)
    hints=r!=0
    twice=r==2
    both=twice.any()
    index=np.arange(len(links),dtype=np.int32)
    times=[np.zeros(n,dtype=np.int32)]
    choice=[None]
    for meal in range(1,32):
        T=np.full(n,10000,np.int32)
        stop=times[-1][dst[hints]]
        if meal>1 and both:stop[r[hints]==2]=times[-2][dst[twice]]
        for _ in range(16):
            u=T[dst]
            u[hints]=stop
            u+=d
            new=np.minimum.reduceat(u,first)
            if not (new<T[:end]).any():break
            T[:end]=np.minimum(new,T[:end])
        if T.min()>400:break
        times.append(T)
        choice.append(np.minimum.reduceat(np.where(u==T[src],index,999999),first))
    return ids,links,times,choice,end

def solve(k,z,h,opt):
    if k.bridge:return ()
    ids,links,times,choice,end=graph(k,16300)
    canon=geometry(k)
    best=(0,0,None)
    seen={z:0}
    frontier=[(z,(),0)]
    for state,actions,n in frontier:
        child=(canon[state[0]],canon[state[1]])+state[2:]
        i=ids.get(child)
        if i is not None and i<end:
            for j in range(len(times)-1,max(0,best[0]-n-1),-1):
                d=len(actions)+int(times[j][i])
                if d<=400 and (j+n,-d)>best[:2]:
                    best=(j+n,-d,(actions,j,i))
                    break
            continue
        if len(frontier)>300 or len(actions)>49:continue
        for v,r,path in edges(k,state):
            if len(actions)+len(path)<seen.get(v,999):
                seen[v]=len(actions)+len(path)
                frontier.append((v,actions+path,n+r))
    if not best[2]:return ()
    actions,j,i=best[2]
    out=list(actions)
    while j>0 and i<end and len(out)<400:
        p=choice[j][i]
        if p>=len(links):return ()
        i,r,path=links[p]
        if not path:return ()
        out.extend(path)
        j-=r
    return tuple(out[:400])

