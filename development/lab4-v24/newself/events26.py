"""Prioritized capacity-constrained production graph."""
from events25 import Clock,INV,POT,progress,incident,solve,recover
from functools import lru_cache
from heapq import heappush, heappop
from joint11 import options
from time import perf_counter
import numpy as np


def market(k,limit=2,slack=2):
    avail=[c for _,c,ok in options(k) if ok]
    if not avail:return ()
    entries=[]
    for h,src,dst in ((3,k.onions,k.pots),(5,k.plates,k.pots),(9,k.pots,k.goals)):
        for p in src:
            for q in dst:
                arms=[]
                for c in avail:
                    sites=[s for s,d in k.dist[c].items() if d==1]
                    for f in sites:
                        for g in sites:
                            if f==g:continue
                            L=k.dist[p][f];R=k.dist[q][g]
                            val=L+R-k.link[p,q]
                            if val>slack:continue
                            merit=val+.19*abs(L-R)
                            arms.append((merit,(c,h,f,g)))
                for _,rec in sorted(arms)[:limit]:
                    if rec not in entries:entries.append(rec)
    sites=k.onions+k.plates+k.goals+k.pots+tuple(dict.fromkeys(c for c,h,f,g in entries))
    cost=len(k.floor)+sum(sum(d==1 for d in k.dist[c].values()) for c in sites)
    if cost>64 and limit>0:
        return market(k,limit-1,slack)
    return tuple(entries)


def rate(k):
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    costs=[]
    for p in k.pots:
        a=k.link[o,p]
        r=(a*5+k.link[p,b]+k.link[b,p]+k.link[p,g]+k.link[g,o])/2.
        costs.append(r)
    return min(46.,max(17.,min(costs),.78*min(costs)+.22*max(costs)))


class Select(Clock):
    def __init__(self,k,arms=(),lag=0):
        super().__init__(k,tuple(dict.fromkeys(c for c,h,f,g in arms)),lag)
        self.stash={h:tuple((self.ix[f],0,1,0,(self.ix[g]+1)*10+h) for c,item,f,g in arms if h==item) for h in (3,5,9)}

    def _jobs(self,a,b,v,w,s):
        if s<0 and a==1:
            out=super()._jobs(a,b,v,w,-s)
            out=[(p,r,u,x,s)for p,r,u,x,g in out]
            out.append((-s//10-1,0,10+(-s)%10,0,0))
            return out
        return super()._jobs(a,b,v,w,s)


def bias(z):
    x,m,a,b,v,w,s=z
    q=INV[a]+INV[b]+POT[v]+POT[w]+(INV[abs(s)%10]+1 if s else 0)
    if v<=20:q+=.09*(10-v)
    if w<=20:q+=.09*(10-w)
    if s:q-=1.3
    if a%10==5 and min(v,w)>20:q-=1.5
    if b%10==5 and min(v,w)>20:q-=1.5
    return q


def build(net,roots,cap=60000,eta=0,check=False):
    beta=eta or rate(net.k)*.94
    states=[];idx={};found={}
    frontier=[]
    for z in roots:
        if z not in found:
            heappush(frontier,(-1e6,0,0,z))
            found[z]=-1e6
    ptr=[];waiting=[]
    t0=perf_counter()
    while frontier and len(states)<cap:
        rank,t,n,z=heappop(frontier)
        if z in idx:continue
        i=idx[z]=len(states)
        states.append(z)
        ptr.append(len(waiting));used=set()
        for child,d,r,f in net.edges(z):
            if child in used:continue
            used.add(child)
            if child not in idx:
                tt,nn=t+d,n+r
                value=tt-beta*(nn+bias(child)/27)
                if value<found.get(child,1e6):
                    found[child]=value
                    heappush(frontier,(value,tt,nn,child))
            waiting.append((i,child,r,d,f))
        if ptr[-1]==len(waiting):
            waiting.append((i,z,0,900,0))
    edges=[]
    dest=[]
    for i,child,reward,d,flip in waiting:
        j=idx.get(child)
        if j is None:continue
        if not edges or edges[-1][0]!=i:
            while len(dest)<i:
                dest.append(len(edges))
                edges.append((len(dest)-1,len(dest)-1,0,900,0))
            dest.append(len(edges))
        edges.append((i,j,reward,d,flip))
    while len(dest)<len(states):
        dest.append(len(edges))
        edges.append((len(dest)-1,len(dest)-1,0,900,0))
    if check:print('found',len(found),'pending',len(waiting),'beta',round(beta,2),'timing',round(perf_counter()-t0,3),flush=True)
    return states,idx,edges,dest


def test(m,cap=60000,lag=0,offset=25,sh=1,verbose=False,ordered=True,custom=None,scale=.94):
    from inspect_routes import get,step
    from baseline import mem
    r,k,starts,moves=get(m)
    t0=perf_counter()
    arms=market(k,sh)
    if custom:arms=custom
    c=Select(k,arms=arms,lag=lag)
    roots=[];data=[]
    for z,actions in zip(starts,moves):
        n=0
        for j,(a,b) in enumerate(actions):
            if j>=offset and not z[5]:
                y=c.translate(z)
                roots.append(y)
                data.append((j,n,z,y))
                break
            z,d=step(k,z,a,b);n+=d
    t1=perf_counter()
    states,seen,edges,ptr=build(c,roots,cap,eta=rate(k)*scale,check=verbose)
    t2=perf_counter()
    eta,policy=solve(states,edges,ptr,ordered=ordered)
    t3=perf_counter()
    old=list(map(len,r['orders']))
    new=[]
    for j,n,z,u in data:
        costs=eta[:,seen[u],0] if ordered else eta[:,seen[u]]
        cnt=int(np.searchsorted(costs,400-j,side='right')-1)
        act=recover(c,u,cnt,states,seen,edges,policy,ordered)
        d=0
        for a,b in act:
            z,h=step(k,z,a,b);d+=h
        if ordered:
            assert d>=cnt and len(act)<=400-j,(m,d,cnt,len(act),j)
        new.append(d+n)
    gain=[b-a for a,b in zip(old,new)]
    if verbose:print('arms',arms,'new',new,'old',old,'addr',c.addr.cache_info(),'find',c.find.cache_info(),flush=True)
    print(m,len(states),len(edges),'arms',len(arms),'mean',round(float(np.mean(old)),3),round(float(np.mean(new)),3),'gain',sum(max(x,0) for x in gain),'times',*[round(x,3) for x in (t1-t0,t2-t1,t3-t2,perf_counter()-t3)],mem(),flush=True)
    return gain


if __name__=='__main__':
    import sys,gc
    cap,lag,offset,sh=map(int,sys.argv[1:5])
    for m in sys.argv[5:]:
        test(int(m),cap,lag,offset,sh,True)
        gc.collect()


