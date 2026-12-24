"""Yield along the last viable service path when too late to cook again."""
from functools import lru_cache
from closing9 import first
from robust import journeys

@lru_cache(8192)
def route(k,s,hand,timers):
    if hand==9:
        return min(((len(p),p) for c in k.goals for _,p in journeys(k,s,-1).get(c,())),default=(500,()))
    if hand!=5:return (500,())
    best=500,()
    for c,t in zip(k.pots,timers):
        if t>20:continue
        for face,p in journeys(k,s,-1).get(c,()):
            n,tail=route(k,face,9,())
            dt=max(len(p),t+1)
            if dt+n<best[0]:best=(dt+n,p[:-1]+(4,)*(dt-len(p))+(5,)+tail)
    return best

def finish(k,z,i,h,style):
    if h>23 or k.bridge or k.feed:return None
    j=1-i
    s,t,me,other=z[i],z[j],z[i+2],z[2+j]
    a,path=route(k,t,other,z[4])
    if not path or a>h or me==9:return None
    if other==5 and (me==5 or max(z[4])<=20):return None
    if style==2 and other!=9:return None
    if style==3 and a+5<h:return None
    if me==5 and max(z[4])<=20:return None
    if style==4 and other==5 and h>11:return None
    future=[t//4]
    for u in path[:6]:
        t=k.moves[t][u]
        future.append(t//4)
    if s//4 in future[1:]:
        # Leave the service path, or move along it until a turn-off is available.
        choices=[]
        for move,end in enumerate(k.moves[s][:4]):
            p=end//4
            if p==s//4 or p in future[:2]:continue
            choices.append((future.index(p) if p in future else 10,move))
        return max(choices)[1] if choices else None
    if style!=4 and s//4 not in future and any(x//4 in future[1:4] for x in k.moves[s][:4]):
        return 4
    return None
