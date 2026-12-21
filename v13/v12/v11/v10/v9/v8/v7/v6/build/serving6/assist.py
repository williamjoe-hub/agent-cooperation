"""Assist a teammate who leaves fully cooked soup unattended."""
from cross import serve
from hatch import provision as original
from robust import alone

def closing(actor,z,mode):
    k,i,alt=actor.k,actor.i,actor.generic
    s,q,h,v,timers,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    remaining=401-alt.n
    if remaining>32 or min(timers)>=remaining or alt.repeats>=2:return None
    if h==9 and mode=='close':return None
    if min(actor.scores) < actor.acc*.19 or not actor.special:return None
    if any(len(k.dist[p]) != len(k.moves) for p in k.goals+k.onions+k.pots+k.plates):return None
    if mode=='close' and v==5 and actor.matewait<11 and sum(t<remaining for t in timers)<2:return None
    state=(s,h,timers,items)
    block=q//4 if mode=='solo' else -1
    seq=alone(k,block,state,remaining)
    if not seq:return None
    if k.moves[s][seq[0]]//4==q//4:
        seq=alone(k,q//4,state,remaining)
        if not seq:return None
    actor.custom=True
    return seq[0]

def try_policy(actor, z, mode):
    k, i = actor.k, actor.i
    if k.bridge:
        return original(actor,z)
    s,q,h,v,timers,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    actor.custom=False
    ready=[p for p,t in zip(k.pots,timers) if t==0]
    prev=getattr(actor,'dinner',None)
    actor.dinner=ready
    actor.afterwait=actor.afterwait+1 if ready and prev and ready==prev else 0
    actor.matewait=getattr(actor,'matewait',0)+1 if v==5 else 0
    if mode in ('close','solo'):return closing(actor,z,mode)
    if not actor.special or not ready or actor.acc<17 or min(actor.scores)<.16*actor.acc:
        return None
    if h==9 or not all(s in k.dist[p] for p in k.pots+k.plates+k.goals):return None
    if mode=='focus' and (actor.matewait<9 or actor.afterwait<6):return None
    if mode=='active' and actor.afterwait<8:return None
    if mode=='urgent' and actor.afterwait<19:return None
    if mode=='last' and actor.generic.n<370 and actor.afterwait<32:return None
    if mode=='last' and actor.generic.n<370 and actor.generic.error<.24:return None
    if v==5 and min(k.dist[p].get(q,99) for p in ready)<=4 and actor.matewait<15 and len(ready)==1:return None
    if v==5 and actor.matewait<8 and len(ready)==1:return None
    if h==5:
        target=min(ready,key=lambda p:k.dist[p][s]+.5*min(k.link[p,g] for g in k.goals))
        a=serve(k,target,s,0)[s]
    elif h==1:
        options=[c for c,m in items if m==9 and s in k.dist[c]]
        if options:
            target=min(options,key=lambda c:k.dist[c][s])
        else:
            options=k.plates+tuple(c for c,m in items if m==5 and s in k.dist[c])
            target=min(options,key=lambda c:k.dist[c][s]+min(k.link[c,p] for p in ready))
        a=k.first[target][s]
    elif h==3 and (max(timers)==0 or actor.afterwait>=23):
        free=[c for c in k.counters if c not in dict(items) and s in k.dist[c]]
        if not free:return None
        target=min(free,key=lambda c:k.dist[c][s]+.7*min(k.link[c,p] for p in k.plates))
        a=k.first[target][s]
    else:return None
    if a<4 and k.moves[s][a]//4==q//4:
        alt=k.detour(s,q//4,target)
        if alt<0: return None
        a=alt
    if actor.generic.repeats>=4:return None
    actor.custom=True
    return a

def provision(actor,z):
    return try_policy(actor,z,'urgent')
