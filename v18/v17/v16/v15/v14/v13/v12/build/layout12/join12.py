"""Preserve the incumbent opening while allowing a faster shelf cycle."""
from functools import lru_cache
from coord import connect,distance
from dynamics import step

@lru_cache(8192)
def improve(k,z,old,entries):
    cutoff = 400 - entries[0][1][-1]
    # Keep at least the opening joint actions if an approach still fits.
    # Recheck that hands and counters match the first interaction in the cycle.
    states=[z]
    for a,b in old[:min(cutoff,3)]:
        u,_=step(k,states[-1],a,b)
        if u[2:]!=z[2:]:break
        states.append(u)
    for t in range(len(states)-1,-1,-1):
        current=states[t]
        for goals,orders,actions in entries:
            bound=max(distance(k,g).get(s,501) for s,g in zip(current[:2],goals))
            if t+bound+orders[-1]>400:continue
            q=connect(k,current,((goals,orders,actions),),400-t)
            if q and t+len(q)<=400:return old[:t]+q
    return old

