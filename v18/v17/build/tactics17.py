"""Shelf management experiments in the development simulator."""
from dynamics import step
from robust import journeys
from functools import lru_cache
def tactic(e,r,k,z,i,m,t,a):
    s,q,x,y,h,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if 30<=m<40:
        from lane17 import clear
        return clear(r,k,z,i,m,t,a)
    if m>=40:return more(e,r,k,z,i,m,t,a)
    if r.error()<.15 or r.repeat>2 or min(h)==0 and t>357:return
    main=30;spare=39
    if not hasattr(r,'ok'):
        r.ok=0;r.off=0;r.items17={};r.suspect=0
    for c,at in list(r.items17.items()):
        if c not in it:
            if r.held==0 and y==3:r.ok+=1
            del r.items17[c]
        elif t-at>14 and t-at<=15:r.suspect+=1
    for c,w in it.items():
        if w==3:r.items17.setdefault(c,t)
    demand=sum(max(v-20,0)for v in h)
    ready=min(h)
    stock=sum(v==3 for v in it.values())
    sx,sy=s//4%9,s//36
    qx,qy=q//4%9,q//36
    def goto(c):
        act=k.first[c][s]
        if k.moves[s][act]//4!=q//4:return act
    def near(candidates):
        if candidates:return goto(min(candidates,key=lambda c:k.dist[c][s]))
    if x in (5,9):return
    if m in (20,21,22,23,24,25):
        wide=m in (21,23,25)
        if sx>=4 and x==1 and 3 in it.values() and demand>0 and ready>=7:
            onion=[u for u in it if it[u]==3 and u in (12,21,30,39)]
            if onion and k.dist[min(onion,key=lambda p:k.dist[p][s])][s]<10 and (y!=3 or demand>1):
                return near(onion)
        if sx==4 and x==3 and h[1]>20 and not(qx==4 and qy==3):
            return goto(32)
        if sx<=2 and (r.ok or m in (20,21) or r.suspect<1):
            spare=21 if m in (20,23,24)else 39
            allowed=[main,spare]if wide else [main]
            if x==3 and demand>stock+(y==3) and qx>2 and (y!=5 or ready<=8) and t<358:
                goals=[c for c in allowed if c not in it]
                if goals and (h[1]>20 or y in (5,9) or r.ok) and r.freeze<11:return goto(goals[0])
            if x==1 and stock>0 and qx>=4 and (r.ok or r.suspect==0) and demand>stock+(y==3):
                return goto(k.onions[0])
        if m in (24,25) and sx<=3 and x==3 and a==5:
            c=s//4+(-9,9,1,-1)[s%4]
            if c in k.counters and (c!=main or r.suspect>r.ok) and demand>0:
                return goto(32 if h[1]>20 else 6)
    if m in (26,27,28,29):
        if x==3 and demand and r.freeze<24:
            c=s//4+(-9,9,1,-1)[s%4]
            if (a==5 and c in k.counters and (m in (26,27) or r.suspect>=1 or c!=main)):
                return goto(32 if h[1]>20 else 6)
            if m in (27,29)and sx<=4 and h[1]>20 and not(qx==4 and qy<=4):
                return goto(32)
        if x==1 and sx>=4 and main in it and it[main]==3 and h[1]>20 and ready>=8:
            return goto(main)

