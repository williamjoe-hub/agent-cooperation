"""Search for a short cycle by starting at the serving window, after an order."""
from functools import lru_cache
from replan14 import canon,edges,_potential,heappush,heappop,step,encode,eligible,realized
from line14 import Team as Prior
from work13 import area
import numpy as np

def starts(k,C):
    # Seed the graph at multiple points in the production cycle. At a delivery
    # the second cook often already has the next ingredient or plate in hand.
    z=set()
    def poses(p):
        return [s for s,d in k.dist[p].items() if d==1]
    for goal in poses(k.goals[0]):
        for p,hand in [(k.onions[0],3),(k.plates[0],5),(k.pots[0],1),(k.pots[1],1)]:
            for w in poses(p):
                if w//4==goal//4:continue
                for eta in ((0,4,9,14,19) if hand==5 else (23,22,21,2,12,19)):
                    for timers in [(eta,23),(23,eta)]:
                        if C[goal]<C[w]:z.add((C[goal],C[w],1,hand,timers,()))
                        else:z.add((C[w],C[goal],hand,1,timers,()))
    return sorted(z)

@lru_cache(1)
def graph(k,mode,cap):
    C=canon(k,-1)
    nodes=starts(k,C)
    ids={}
    targets=[];ptr=[];links=[];seen=set(nodes)
    eta=min(35,max(19,3.1*min(k.pot_cost.values())+7))
    gamma=.95
    frontier=[(-100,0,0,u) for u in nodes]
    waitlist=[]

    while frontier and len(ids)<cap:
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

def propose(k,z,h,old,mode=5,cap=10800):

    ids,links,times,choice,end=graph(k,mode,cap)
    C=canon(k,-1)
    best=(0,0,None)
    seen={z:0}
    frontier=[(z,(),0)]
    u=z;count=0
    for t,(a,b) in enumerate(old[:h]):
        u,r=step(k,u,a,b)
        count+=r
        if a!=5 and b!=5:continue
        x,y=C[u[0]],C[u[1]]
        v=(x,y)+u[2:] if x<y else (y,x,u[3],u[2],u[4],u[5])
        if v in ids:frontier.append((u,old[:t+1],count))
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
        if len(frontier)>550 or len(actions)>58:continue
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
def upgrade(k,z,h,opt,old):
    candidate=propose(k,z,h,old)
    if candidate and realized(k,z,candidate,h,opt)>realized(k,z,old,h,opt):
        return candidate
    return old

class Team(Prior):
    def pair(self,obs):
        t=obs["step"]
        if (t==17 and self.k is not None and self.start==0 and
                t<len(self.actions) and eligible(self.k)):
            self.actions=self.actions[:t]+upgrade(self.k,encode(self.k,obs),400-t,self.option,self.actions[t:])
        return super().pair(obs)
