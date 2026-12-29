"""Material flow over a temporarily occupied relay shelf in a connected layout."""
from functools import lru_cache
import numpy as np
from team import _segment,_choices
from dynamics import step,encode
from transfer8 import eligible,realized,walls
from heapq import heappush,heappop
from swarmteam import _potential
from transpose10 import Team as Prior

@lru_cache(64)
def options(k):
    cross=[]
    for c in walls(k):
        saved=[]
        for h,src,dst in ((3,k.onions,k.pots),(5,k.plates,k.pots),(9,k.pots,k.goals)):
            best=max(k.link[p,q]-k.link[p,c]-k.link[c,q] for p in src for q in dst)
            saved.append(best)
        score=max(1.3*saved[0]+1,saved[1],saved[2])+0.13*sum(max(-3,s) for s in saved)
        cross.append((score,c,tuple(h for h,x in zip((3,5,9),saved) if x>=-2)))
    return tuple(sorted(cross, reverse=True))

@lru_cache(32)
def canon(k,c):
    out={}
    targets=k.onions+k.pots+k.plates+k.goals+((c,) if c>=0 else walls(k))
    offsets=(-k.w,k.w,1,-1)
    for p in k.floor:
        unknown=[4*p+i for i,a in enumerate(offsets) if p+a not in targets]
        for s in range(4*p,4*p+4):
            out[s]=unknown[0] if s in unknown else s
    return out

def edges(k,z,mode):
    s,t,a,b,timers,items=z
    # Reuse at most one shelf in each graph to keep its branching factor small.
    if mode>=0:
        _,c,allowed=options(k)[mode]
    else:
        if items:
            c=items[0][0]
            allowed=()
        else:
            for u,r,path in _choices(k,z):
                if not u[5]:yield u,r,path
            picks=[]
            for h,x in ((a,s),(b,t)):
                if h==1:continue
                p=k.goals if h==9 else k.pots
                for score,c,allowed in options(k):
                    if h not in allowed:continue
                    gain=max(k.dist[g][x]-k.dist[c][x]-k.link[c,g] for g in p)
                    if gain>=-1:
                        picks.append((gain-.09*k.dist[c][x]+.04*score,c,allowed))
            if not picks:return
            score,c,allowed=max(picks)
        
    stored=items[0][1] if items else 0
    openpots=tuple((g,0)for v,g in zip(timers,k.pots) if v>20)
    hot=tuple((g,v)for v,g in zip(timers,k.pots) if v<=20)
    want=sum(v-20 for v in timers if v>20)
    onions=(a==3)+(b==3)+(stored==3)
    plates=(a==5)+(b==5)+(stored==5)
    def dest(pos,h,other):
        if h==1:
            work=[]
            if want>onions or hot and plates and not onions:work.append((k.onions[0],0))
            if len(hot)>plates or 21 in timers and not plates and other==3:work.append((k.plates[0],0))
            if stored:work.append((c,0))
            elif other in allowed and k.dist[c][pos]<=7:work.append((c,30))
            return work
        if h==3:
            work=list(openpots)
            if not work:work.extend((p,30) for p,v in hot)
        elif h==5:work=list(hot)
        else:work=[(k.goals[0],0)]
        if not stored and h in allowed:
            sites=k.goals if h==9 else k.pots
            d=k.dist[c][pos]
            if any(k.dist[p][pos]>=d+k.link[c,p]-1 for p in sites):work.append((c,0))
        return work
    A=dest(s,a,b)
    B=dest(t,b,a)
    for x,u in A or [(None,0)]:
        for y,v in B or [(None,0)]:
            if mode<0 and not items and x!=c and y!=c:continue
            if x==y:
                if x is None or x==c and (stored or a==b):continue
                if x in k.pots and (a==b==5 or a==b==3 and timers[k.pots.index(x)]==21):continue
                if x==c and b==1:v=k.dist[c][s]
            if u==v==30:continue
            seg=_segment(k,s,t,x,y,u,v)
            if not seg:continue
            moves,l,r=seg
            m=len(moves)
            ts=tuple(max(0,tick-m+1) if tick<=20 else tick for tick in timers)
            new,order=step(k,(l,r,a,b,ts,items),*(5 if aa==5 else 4 for aa in moves[-1]))
            if new[2:4]!=(a,b):yield new,order,moves

@lru_cache(1)
def graph(k,mode,cap):
    C=canon(k,options(k)[mode][1] if mode>=0 else -1)
    src=next(iter(k.dist[k.onions[0]]))
    # Free rotations at non-interaction poses can share the same node.
    floor=list(dict.fromkeys(C[s] for s in k.dist[k.onions[0]] if s//4!=src//4))
    nodes=[(src,s,1,1,(23,23),()) for s in floor]
    ids={}
    targets=[];ptr=[];links=[];seen=set(nodes)
    eta=min(39,max(19,3.7*min(k.pot_cost.values())+6))
    gamma=.92 if mode<0 else .82
    frontier=[(-100,0,0,u) for u in sorted(nodes)]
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
                rank=h*.98 - eta*(r+_potential(k,child,2,0)/9)*gamma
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

def propose(k,z,h,mode=0,cap=24700):

    ids,links,times,choice,end=graph(k,mode,cap)
    C=canon(k,options(k)[mode][1] if mode>=0 else -1)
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
    if z[5]:
        return old
    cap=16300 if mode<0 else 17500
    candidate=propose(k,z,h,mode,cap)
    if candidate and realized(k,z,candidate,h,opt)>realized(k,z,old,h,opt):
        return candidate
    return old


class Team(Prior):
    def pair(self,obs):
        t=obs["step"]
        if (t in (7,9,11) and self.k is not None and self.start==0 and
                t<len(self.actions) and eligible(self.k)):
            menu=options(self.k)
            mode={7:0,9:1,11:-1}[t]
            if (menu and menu[0][2] and
                    (mode<0 or len(menu)>mode and menu[mode][0]>=1 and menu[mode][2])):
                z=encode(self.k,obs)
                tail=upgrade(self.k,z,400-t,self.option,self.actions[t:],mode)
                self.actions=self.actions[:t]+tail
        return super().pair(obs)
