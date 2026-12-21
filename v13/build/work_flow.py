"""Batch onion supply through windows. Service stoves via the best reachable face."""
from robust import journeys
from work13 import track
from work_rescue import save_path
from functools import lru_cache
def aisle(r,k,z,i,h,m):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    stock=dict(it)
    if r.stack:
        p,a,b=r.stack[-1]
        if s==p and x==a and k.moves[p][b]//4!=q//4:
            r.stack.pop();return b
        r.stack.clear()
    free=[p for p,v in zip(k.pots,t) if v>20]
    hot=[p for p,v in zip(k.pots,t) if v<=20]
    fast=32
    plate=61
    origin=9
    goal=17
    d=k.dist
    west=s//4%9<=2
    center=s//4%9==4
    otherside=q//4%9>=4
    cells=(30,21,12,39)
    if m in (31,34,37):cells=(30,39,21,12)
    ready=[c for c in cells if stock.get(c)==3]
    want=sum(a-20 for a in t if a>20)-(y==3)
    due=min(t)
    late=r.since>53 or r.hand>=19
    helping=otherside and not late and r.jobs[1]+r.jobs[2]>0
    supply=(2 if m in (30,31,36) else 3)
    if helping and m in (32,34,35,37):supply=4
    if m in (36,37) and (h<72 or r.since<34 and r.error()<.35):return
    if r.carry>23 or r.reps>=2:return
    lock=6
    if x==9:target=goal
    elif x==5 and hot:
        target=min(hot,key=lambda p:max(d[p][s],t[k.pots.index(p)]+1)+.3*k.link[p,goal])
    elif x==5:return
    elif x==3:
        if west and len(ready)<min(supply,want-1) and not (s//4>=46 and d[fast][s]<7):
            target=next((c for c in cells if c not in stock),None)
        elif free:
            target=min(free,key=lambda p:d[p][s]+5*(t[k.pots.index(p)]-21))
        else:return
    else:
        take=bool(hot) and (not free or y!=5 or late)
        if take and free and (y==5 and r.hand<24 or helping and west and r.heat<16 and m not in (30,33)):
            take=False
        if take and free and y!=3 and due>7 and fast in free and ready and m in (30,31,32,36,37):take=False
        if take and not (west and len(ready)<min(want,supply) and y!=3 and due>6 and h>58):
            target=plate
        elif not free:return
        elif west and len(ready)<=min(supply,want-1) and not (ready and s//4>=46):
            target=origin
        elif ready:
            target=min(ready,key=lambda c:d[c][s]+min(k.link[c,p]for p in free))
            if west:return
        else:
            target=origin
    if target is None:return
    if m in (33,35) and not (west or center or s//4>=46 and s//4%9<=4) and x!=1:return
    a=k.first[target][s]
    if a==5 and x==5 and t[k.pots.index(target)]>0:return 4
    if k.moves[s][a]//4==q//4:
        paths=track(k,s,q//4,target)
        if not paths:return
        path=min(paths)[1]
        if len(path)>d[target][s]+5:return
        save_path(r,k,z,i,path,min(lock,len(path)-1))
        if r.stack:return r.stack.pop()[2]
        return
    return a

