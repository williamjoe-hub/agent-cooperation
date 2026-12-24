"""Reconnect a shared opening to an offline cycle before cooking begins."""
from functools import lru_cache
from coord import distance,route
from dynamics import step

@lru_cache(16)
def front(k,timers,entries):
    options={}
    for goals,orders,actions in entries:
        s,t=(g if g>=0 else -4*g for g in goals)
        u=(s,t,1,1,timers,())
        for d in range(15):
            if min(u[4])<=20:break
            targets=tuple(u[i] if next((a[i] for a in actions[d:] if a[i]!=4),4)==5
                          else -(u[i]//4) for i in (0,1))
            options.setdefault(u[2:],[]).append((targets,d,actions))
            u,_=step(k,u,*actions[d])
    return options

@lru_cache(4096)
def improve(k,z,old,entries):
    menu=front(k,z[4],entries)
    states=[z]
    for a,b in old[:8]:
        u,_=step(k,states[-1],a,b)
        if min(u[4])<=20:break
        states.append(u)
    for t in range(len(states)-1,-1,-1):
        current=states[t]
        for goals,d,actions in menu.get(current[2:],()):
            budget=400-len(actions)+d-t
            lower=max(distance(k,g).get(s,501) for s,g in zip(current[:2],goals))
            if lower>budget:continue
            path=route(k,current[:2],goals,min(budget,lower+2))
            if path is not None:return old[:t]+path+actions[d:]
    return old

