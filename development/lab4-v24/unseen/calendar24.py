"""Planning reference-conditioned routes with a finite-horizon delivery-time table."""
from functools import lru_cache
import numpy as np
from work13 import area,enact
from dynamics import step,encode
import tide24
from tide24 import expand,merit,layout,predict
MODE=0

def opening(k,i):
    o=k.onions[0]
    start=min(x for x,d in k.dist[o].items()if d==1)
    seeds=[]
    for a,q in enumerate(k.moves[start][:4]):
        if q//4==start//4:continue
        q=q//4*4+(a^1)
        seeds.append((start,q,3,1,(23,23),()))
        seeds.append((q,start,1,3,(23,23),()))
    return seeds

@lru_cache(6)
def closure(k,i,sty,cap,store):
    states=opening(k,i)
    lookup={z:n for n,z in enumerate(states)}
    arcs=[];ptr=[]
    for n,z in enumerate(states):
        ptr.append(len(arcs))
        for child,r,seq,d in expand(k,i,z,sty,1):
            if len(child[5])>store:continue
            t=lookup.get(child)
            if t is None:
                if len(states)>=cap:continue
                t=lookup[child]=len(states)
                states.append(child)
            arcs.append((n,t,r,len(seq),seq))
        if len(arcs)==ptr[-1]:arcs.append((n,n,0,2000,()))
    if not arcs:return None
    src,dst,rew,cost=np.asarray([a[:4]for a in arcs],dtype='i').T
    idx=np.arange(len(arcs),dtype='i')
    ptr=np.asarray(ptr,dtype='i')
    served=rew>0;target=dst[served];two=rew[served]>1
    length=len(states)
    times=[np.zeros(length,dtype='i')]
    policy=[None]
    for level in range(1,31):
        eta=np.full(length,9000,dtype='i')
        exact=times[-1][target]
        if level>1:exact[two]=times[-2][target[two]]
        for _ in range(25):
            candidate=eta[dst]
            candidate[served]=exact
            candidate+=cost
            better=np.minimum.reduceat(candidate,ptr)
            if not (better<eta).any():break
            eta=np.minimum(eta,better)
        if eta.min()>405:break
        times.append(eta)
        policy.append(np.minimum.reduceat(np.where(candidate==eta[src],idx,len(arcs)),ptr))
    return lookup,arcs,np.stack(times,axis=1),policy

def read_plan(arcs,policy,root,n,steps):
    out=[]
    while n>0 and len(out)<steps:
        e=policy[n][root]
        if e>=len(arcs):return
        _,root,r,_,seq=arcs[e]
        if not seq:return
        out.extend(seq)
        n-=r
    return tuple(out)

@lru_cache(4096)
def project(k,i,z,sty,h,cap,store,depth,width):
    table=closure(k,i,sty,cap,store)
    if table is None:return ()
    lookup,arcs,times,policy=table
    rate=max(18,layout(k).mean)
    best=-1e9;solution=None;seen={}
    frontier=[(z,0,(),0.)]
    for d in range(depth+1):
        pool={}
        for state,n,prefix,bonus in frontier:
            t=len(prefix)
            if t>h:continue
            idx=lookup.get(state)
            if idx is not None:
                tt=times[idx]
                rem=h-t
                have=int(tt.searchsorted(rem,side='right'))-1
                if have>0:
                    done=int(tt[have])
                    gap=int(tt[have+1]-done)if have+1<len(tt)else rate
                    value=n+have+min(.96,(rem-done)/max(8,0.25*rate+0.75*gap))
                    value+=.0009*bonus-.00015*(t+done)
                    if value>best:
                        best=value;solution=prefix,idx,have
            if d>=depth or t>=110:continue
            current=merit(state)
            for end,r,moves,delay in expand(k,i,state,sty,1):
                newt=t+len(moves)
                if seen.get((end,n+r),999)<=newt:continue
                seen[(end,n+r)]=newt
                val=merit(end)
                change=bonus+(80-newt)*(r+val-current)
                score=n+r+val+.001*change-newt/rate
                if end not in pool or score>pool[end][0]:
                    pool[end]=score,(end,n+r,prefix+moves,change)
        if not pool:break
        frontier=[pair for score,pair in sorted(pool.values(),key=lambda x:-x[0])[:width]]
    if solution:
        prefix,idx,n=solution
        if len(prefix)>=42:return prefix[:42]
        tail=read_plan(arcs,policy,idx,n,42-len(prefix))
        if tail:return (prefix+tail)[:42]
    return ()

class Forecast(tide24.Forecast):
    def plan(self,k,z,i,h):
        if not self.active or self.revisit[z]>=3:
            self.route.clear()
            return
        if self.route and self.route[-1][0]!=z:self.route.clear()
        if not self.route:
            seq=()
            if h>80:
                cap,storage,depth,width=((1850,0,7,8),(2250,1,7,9),(3500,0,10,8),(2700,0,14,9))[MODE]
                seq=project(k,i,z,self.style,h,cap,storage,depth,width)
            if not seq:seq=tide24.solve(k,i,z,self.style,min(97,h),0)
            if not seq:return
            v=z
            for a in seq[:32]:
                self.route.append((v,a))
                b=predict(k,v,1-i,self.style)
                v,_=step(k,v,*((b,a)if i else(a,b)))
            self.route.reverse()
        return self.route.pop()[1]

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'calendar24'):e.calendar24=Forecast()
    r=e.calendar24
    z=encode(e.k,obs)
    r.watch(e.k,z,e.role)
    a=r.plan(e.k,z,e.role,obs['remaining'])
    if a is None:r.action=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.action=enact(e,a)
    return r.action
