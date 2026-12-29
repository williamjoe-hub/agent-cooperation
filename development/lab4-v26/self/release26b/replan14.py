"""Cooperative route improvement that considers the exit side of a cooker."""
from functools import lru_cache
from dynamics import step,encode
from transfer8 import eligible,realized,edges as original,walls
from joint11 import Team as Prior,canon,options,edges as share
from robust import journeys
from team import _follow,_route
from heapq import heappush,heappop
from swarmteam import _potential
import numpy as np

from work_self import paths
def edges(k,z,mode):
    s,t,a,b,ts,it=z
    if mode in (3,5):
        yield from share(k,z,-1)
    if not it:
        yield from original(k,z,True)
    if it:return
    A=paths(k,s,a,ts,mode)
    B=paths(k,t,b,ts,mode)
    if len(A)*len(B)>22:return
    for x,left in A:
        for y,right in B:
            if x==y and (a==b==5 or x in k.plates or x in k.pots and a==b==3 and ts[k.pots.index(x)]==21):continue
            m=min(len(left),len(right))
            p=s//4;q=t//4
            conflict=False
            for n in range(m):
                u,v=left[n][1]//4,right[n][1]//4
                if u==v or u==q and v==p:
                    conflict=True
                    break
                p,q=u,v
            ways=[]
            if conflict:
                if mode==3 or m>14:continue
                if len(left)<=len(right)+2:
                    rest,_=_follow(k,t,y,s//4,left)
                    if rest:ways.append((left,rest,len(left)))
                if len(left)+2>=len(right):
                    rest,_=_follow(k,s,x,t//4,right)
                    if rest:ways.append((rest,right,len(right)))
            else:ways.append((left,right,m))
            for l,r,n in ways:
                times=tuple(max(0,v-n+1) if v<=20 else v for v in ts)
                final=(l[n-1][1],r[n-1][1],a,b,times,it)
                state,d=step(k,final,5 if l[n-1][0]==5 else 4,5 if r[n-1][0]==5 else 4)
                if state[2:4]!=(a,b):
                    yield state,d,tuple((l[j][0],r[j][0]) for j in range(n))


def _builder(k,mode,cap):
    C=canon(k,-1)
    src=next(iter(k.dist[k.onions[0]]))
    # Free rotations at non-interaction poses can share the same node.
    floor=list(dict.fromkeys(C[s] for s in k.dist[k.onions[0]] if s//4!=src//4))
    nodes=[(src,s,1,1,(23,23),()) for s in floor]
    ids={}
    targets=[];ptr=[];links=[];seen=set(nodes)
    eta=min(39,max(19,3.7*min(k.pot_cost.values())+6))
    gamma=.97 if mode!=4 else 1.03
    frontier=[(-100,0,0,u) for u in sorted(nodes)]
    waitlist=[]
    while frontier and len(ids)<cap:
        if len(ids) in (2350, 4450, 6250, 8300):
            yield
        _,t,o,z=heappop(frontier)
        i=ids[z]=len(ids)
        ptr.append(len(waitlist));used=set()
        for nxt,n,path in edges(k,z,mode):
            x,y=C[nxt[0]],C[nxt[1]]
            # Fold mirrored player assignments. Replay every resulting route before adopting it.
            flip=x>y
            child=(y,x,nxt[3],nxt[2],nxt[4],nxt[5]) if flip else (x,y)+nxt[2:]
            if child in used:continue
            used.add(child)
            if child not in seen:
                seen.add(child)
                h=t+len(path);r=o+n
                rank=h - eta*(r+_potential(k,child,2,0)/9)*gamma
                heappush(frontier,(rank,h,r,child))
            waitlist.append((i,child,n,path,flip))
        if not used:waitlist.append((i,z,0,(),False))
    missing={}
    end=len(ids)
    for i,z,n,path,flip in waitlist:
        j=ids.get(z,end)
        if j==end:missing[len(links)]=z
        links.append((j,n,path,flip))
        targets.append((i,j,n,len(path) or 900))
    first=np.asarray(ptr)
    src,dst,r,d=np.asarray(targets,dtype=np.int32).T
    end=len(first)
    n=end+1
    hints=r!=0
    index=np.arange(len(links),dtype=np.int32)
    times=[np.zeros(n,dtype=np.int32)]
    class Policy(list):pass
    choice=Policy([None]);choice.ptr=ptr;choice.missing=missing
    # Minimum time to each remaining order count on the retained graph.
    for meal in range(1,32):
        T=np.full(n,10000,np.int32)
        stop=times[-1][dst[hints]]
        for _ in range(23):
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

class ExitSearch:
    """Finish the same stationary search, regardless of the number of warmup calls."""

    def __init__(self, k, mode, cap):
        self.steps = _builder(k, mode, cap)
        self.stage = 0
        self.result = None

    def advance(self, until):
        while self.result is None and self.stage < until:
            self.stage += 1
            try:
                next(self.steps)
            except StopIteration as stop:
                self.result = stop.value
                self.steps = None
        return self.result


@lru_cache(1)
def exit_search(k, mode, cap):
    return ExitSearch(k, mode, cap)


@lru_cache(1)
def graph(k, mode, cap):
    return exit_search(k, mode, cap).advance(5)


def propose(k,z,h,mode=0,cap=24700):

    ids,links,times,choice,end=graph(k,mode,cap)
    C=canon(k,-1)
    best=(0,0,None)
    seen={z:0}
    frontier=[(z,(),0)]
    for state,actions,n in frontier:
        x,y=C[state[0]],C[state[1]]
        child=(x,y)+state[2:]
        flip=False
        i=ids.get(child)
        if i is None:
            i=ids.get((y,x,state[3],state[2],state[4],state[5]))
            flip=True
        if i is not None and i<end:
            for j in range(len(times)-1,max(0,best[0]-n-1),-1):
                d=len(actions)+int(times[j][i])
                if d<=h and (j+n,-d)>best[:2]:
                    best=(j+n,-d,(actions,j,i,flip))
                    break
            continue
        if len(frontier)>350 or len(actions)>46:continue
        for v,r,path in edges(k,state,mode):
            if len(actions)+len(path)<seen.get(v,999):
                seen[v]=len(actions)+len(path)
                frontier.append((v,actions+path,n+r))
    if not best[2]:return ()
    actions,j,i,flip=best[2]
    out=list(actions)
    while j>0 and i<end and len(out)<h:
        p=choice[j][i]
        if p>=len(links):return ()
        i,r,path,toggle=links[p]
        if not path:return ()
        out.extend(((b,a) for a,b in path) if flip else path)
        flip=flip!=toggle
        j-=r
    return tuple(out[:h])


@lru_cache(256)
def upgrade(k,z,h,opt,old,mode):
    cap=12400 if mode==3 else 14400 if mode==4 else 10500
    candidate=propose(k,z,h,mode,cap)
    if candidate and realized(k,z,candidate,h,opt)>realized(k,z,old,h,opt):
        return candidate
    return old


