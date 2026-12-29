"""Recurring service graph. Evaluate workload by time-to-delivery, then reconnect from a live state."""
from functools import lru_cache
from operator import itemgetter
import numpy as np
from dynamics import encode
from weather25 import Log
from district25 import edges,speed,solve
from freight24 import layout,stock_value,expand
from work13 import area
MODE=0
SETS=((2200,0,0,0,9,7),(3900,0,2,0,10,7),(4600,0,0,1,12,8),(5000,1,1,0,10,8),
      (4000,0,2,2,11,7),(3900,0,0,3,10,7),
      (4300,0,7,4,10,7),(5400,0,8,4,11,7),(3400,0,0,4,11,7))

def seeds(k):
    out=[]
    for f,mask in layout(k).faces[k.onions[0]]:
        for a,t in enumerate(k.moves[f][:4]):
            if t//4==f//4:continue
            q=t//4*4+(a^1)
            out.extend(((f,q,3,1,(23,23),()),(q,f,1,3,(23,23),())))
    return out

def events(k,i,z,sty,var,kind):
    if kind==4:
        from clock25 import combined
        return combined(k,z,i,sty,var)
    if kind==3:
        return expand(k,i,z,sty)
    side=edges(k,z,i,sty,var)
    if kind!=1:return side
    main=expand(k,i,z,sty)
    used={x[0]for x in side}
    return side+tuple(x for x in main if x[0]not in used)

@lru_cache(4)
def table(k,i,sty,mode):
    cap,store,var,kind,_,_=SETS[mode]
    states=seeds(k)
    lookup={z:n for n,z in enumerate(states)}
    actions=[];ptr=[]
    cutoff=0
    for src,z in enumerate(states):
        ptr.append(len(actions))
        for end,n,seq,delay in events(k,i,z,sty,var,kind):
            if len(end[5])>store:continue
            child=lookup.get(end)
            if child is None:
                if len(states)>=cap:
                    cutoff+=1
                    continue
                child=lookup[end]=len(states)
                states.append(end)
            # A blocked response is more likely to change path under the public random escape rule.
            cost=10*len(seq)+(7*delay if kind==2 else 0)
            actions.append((src,child,n,cost,seq))
        if ptr[-1]==len(actions):actions.append((src,src,0,15000,()))
    size=len(states)
    if not size or not actions:return None
    src,dst,gain,cost=np.array([x[:4]for x in actions],dtype='i').T.copy()
    idx=np.arange(len(actions),dtype='i')
    exact=gain>0
    loc=dst[exact]
    double=gain[exact]>1
    ptr=np.asarray(ptr,dtype='i')
    dist=[np.zeros(size,dtype='i')]
    step=[None]
    for quota in range(1,29):
        finish=dist[-1][loc]
        if quota>1:finish[double]=dist[-2][loc[double]]
        remain=np.full(size,21000,dtype='i')
        for _ in range(28):
            byedge=remain[dst]
            byedge[exact]=finish
            byedge+=cost
            new=np.minimum.reduceat(byedge,ptr)
            if not (new<remain).any():break
            remain=np.minimum(remain,new)
        if remain.min()>4230:break
        dist.append(remain)
        step.append(np.minimum.reduceat(np.where(byedge==remain[src],idx,len(actions)),ptr))
    if len(dist)<3:return None
    times=np.stack(dist,axis=1)
    return lookup,actions,times,step,cutoff

def schedule(arcs,policy,idx,count,duration):
    seq=()
    while count>0 and len(seq)<duration:
        e=policy[count][idx]
        if e>=len(arcs):return ()
        _,idx,gain,_,moves=arcs[e]
        if not moves:return ()
        seq+=moves
        count-=gain
    return seq[:duration]

@lru_cache(4096)
def connect(k,z,i,style,h,mode):
    g=table(k,i,style,mode)
    if g is None:return ()
    lookup,arcs,times,policy,_=g
    cap,store,var,kind,width,depth=SETS[mode]
    if z in lookup:
        idx=lookup[z]
        n=int(times[idx].searchsorted(10*h,'right'))-1
        if n>0 and (len(lookup)<cap or n>2 and h>95):return schedule(arcs,policy,idx,n,64)
    rate=speed(k)
    pools=[{}for _ in range(depth+1)]
    pools[0][z]=(0.,z,0,(),0.)
    seen={}
    choice=None;best=-10000
    for level,pool in enumerate(pools):
        for score,x,count,moves,bonus in sorted(pool.values(),key=itemgetter(0),reverse=True)[:width]:
            t=len(moves)
            if t>h or t>95:continue
            if seen.get((x,count),999)<=t:continue
            seen[x,count]=t
            idx=lookup.get(x)
            if idx is not None:
                rem=(h-t)*10
                clock=times[idx]
                n=int(clock.searchsorted(rem,'right'))-1
                if n>0:
                    duration=int(clock[n])
                    if n+1<len(clock):marginal=max(100,min(540,int(clock[n+1])-duration))
                    else:marginal=rate*10
                    score=count+n+min(.978,(rem-duration)/(.83*marginal+1.7*rate))+.27*bonus
                    if score>best:best,choice=score,(moves,idx,n)
                    if len(lookup)<cap:continue
            if level>=depth:continue
            val=stock_value(k,x)
            for child,r,seq,delay in events(k,i,x,style,var,kind):
                dt=t+len(seq)
                total=count+r
                if seen.get((child,total),999)<=dt:continue
                value=stock_value(k,child)
                extra=bonus+.0022*(85-dt)*(r+value-val)-.004*delay
                score=total+value+extra-dt/rate
                dest=pools[level+1]
                old=dest.get(child)
                if old is None or old[0]<score:dest[child]=(score,child,total,moves+seq,extra)
    if choice:
        prefix,idx,n=choice
        return (prefix+schedule(arcs,policy,idx,n,64))[:64]
    return ()

def plan(k,z,i,r,h,mode):
    r.see(k,z,i)
    if not r.accept(k,z,i,10):return
    if r.count>=3:r.route.clear();return
    if not r.route:
        seq=connect(k,z,i,r.style,h,mode)if h>64 else ()
        if not seq:seq=solve(k,z,i,r.style,min(159,h),1)
        if not seq:return
        r.commit(k,z,i,seq,48)
    return r.route.pop()[1]

def choose(e,o,old):
    if area(e.k)<0:return old(e,o)
    if not hasattr(e,'market25'):e.market25=Log()
    r=e.market25
    a=plan(e.k,encode(e.k,o),e.role,r,o['remaining'],MODE)
    return r.send(e,o,old,a)
