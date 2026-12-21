"""Short supply routes around a slowly moving or uncertain teammate."""
from robust import alone, STATIC,WANDER,COORDINATED, journeys
from dynamics import step
from functools import lru_cache

@lru_cache(256)
def shape(k):
    cuts=[]
    for block in k.floor:
        visited={block}
        todo=[min(k.floor-visited)]
        visited.add(todo[0])
        for cell in todo:
            for d in (-k.w,k.w,1,-1):
                nxt=cell+d
                if nxt in k.floor and nxt not in visited:
                    visited.add(nxt); todo.append(nxt)
        if len(visited)<len(k.floor):cuts.append(block)
    return tuple(cuts)

def fallback(alt,z,remaining,radius):
    k=alt.k;i=alt.i
    s=z[i];q=z[1-i];h=z[2+i]
    qcell=q//4
    plan=getattr(alt,'local',None)
    if not plan or plan[-1][0]!=(s,h,z[4],z[5]):
        path=alone(k,qcell,(s,h,z[4],z[5]),min(radius,remaining))
        if not path:return None
        alt.local=plan=[]
        t=z
        for a in path[:28]:
            plan.append(((t[i],t[2+i],t[4],t[5]),a))
            t,_=step(k,t,*((4,a) if i else (a,4)))
        plan.reverse()
    _,a=plan.pop()
    if k.moves[s][a]//4==qcell:
        plan.clear()
        return None
    return a

def adapt(actor,z,remaining,mode):
    alt=actor.generic
    k=actor.k
    if k.bridge or alt.mode>=COORDINATED or alt.n<17:return None
    i=actor.i
    if mode=='passive':
        if alt.error<.325 or alt.changes/alt.n>.11:return None
    elif mode=='short':
        if alt.error<.30:return None
    elif mode=='lost':
        if alt.error<.34 or alt.mode!=WANDER:return None
    elif mode=='wide':
        if alt.error<.32:return None
    return fallback(alt,z,remaining,74 if mode=='short' else 118)

