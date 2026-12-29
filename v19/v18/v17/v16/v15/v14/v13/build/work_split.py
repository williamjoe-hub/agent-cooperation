"""Communicate the intended cooking role through an early plate or onion."""
from functools import lru_cache
@lru_cache(32)
def cells(k,s):
    return tuple(next(v for v in group if s in k.dist[v])for group in (k.onions,k.plates,k.goals))
def split(r,k,z,i,h,m):
    s,x,y,ts,it=z[i],z[i+2],z[3-i],z[4],z[5]
    o,b,g=cells(k,s)
    d=k.dist
    rich=min(k.link[o,p] for p in k.pots)<4
    pots=dict(zip(k.pots,ts))
    free=[p for p in k.pots if pots[p]>20];hot=[p for p in k.pots if pots[p]<=20]
    t=min(ts);v=max(ts)
    if x==9:return k.first[g][s]
    if x==5:
        if not hot:
            if rich or r.carry>16 and (y==5 or t>=22):
                stock=[c for c in k.counters if s in d[c] and c not in dict(it)]
                if stock:return k.first[min(stock,key=lambda c:d[c][s])][s]
            target=min(free,key=lambda p:(pots[p],d[p][s]))
            if d[target][s]==1:return 4
        else:
            target=min(hot,key=lambda p:max(pots[p]+1,d[p][s])+.16*pots[p])
            if pots[target]>0 and d[target][s]==1:return 4
    elif x==3:
        if free:
            target=min(free,key=lambda p:d[p][s]+7*(pots[p]-21))
        elif t==0 and y!=5 and r.heat>8:
            shelves=[c for c in k.counters if s in d[c] and c not in dict(it)]
            if shelves:return k.first[min(shelves,key=lambda c:d[c][s])][s]
            return
        else:
            target=min(hot,key=lambda p:pots[p]+.4*d[p][s])
            if d[target][s]==1:return 4
    else:
        if rich:
            if m<85:return
            urgency=[1,6,10,16,28][m-85]
            fruit=(not hot or y==5 or y==9 and t>0 or r.heat<urgency and (free or y!=3))
            if len(hot)==2 and r.heat>=max(5,urgency//2) and y!=5:fruit=False
        else:
            if m>=85:return
            threshold,lead=[(21,15),(21,9),(22,12),(20,13),(21,19)][m-80]
            fruit=(not hot and t>threshold) or (y==5 and v>20) or (hot and t>lead and free and h>=35)
            if m in (82,84)and y==5 and t<21 and v==21:fruit=False
            if t==0 and y==3 and h<31:fruit=False
        sources=(o,) if fruit else (b,)
        target=min(sources+tuple(c for c,v in it if s in d[c] and v==(3 if fruit else 5)),key=lambda c:d[c][s])
    return k.first[target][s]

