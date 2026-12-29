"""Avoid leading the other cook into an impassable corridor."""
from functools import lru_cache
from passage8 import difficult

@lru_cache(2048)
def pocket(k,s,blocked):
    seen={s,blocked}
    stack=[s]
    for c in stack:
        for delta in (-k.w,k.w,1,-1):
            p=c+delta
            if p not in seen and p in k.floor:
                stack.append(p); seen.add(p)
    return len(stack)

def guard(a,z,act):
    k=a.k;i=a.i
    if z[2+i]!=1 or z[3-i] not in (3,5,9) or not difficult(k):return act
    if getattr(a,'safe_step',None)==(z[i]//4,z[1-i]//4) and a.safe_wait:
        a.safe_wait-=1
        return 4
    s=z[i]//4;q=z[1-i]//4
    if act>=4 or q not in [t//4 for t in k.moves[z[i]][:4]]:return act
    target=k.moves[z[i]][act]//4
    if target in (q,s) or pocket(k,target,s)>5:return act
    choices=[(pocket(k,t//4,s),o,t//4) for o,t in enumerate(k.moves[z[i]][:4]) if t//4 not in (s,q,target)]
    if not choices:return act
    size,d,new=max(choices)
    if size<6:return act
    a.safe_step=(new,q);a.safe_wait=2
    return d

