"""Avoid committing both pots to a cycle with no remaining plate access."""
from functools import lru_cache
from exit24 import towards,path
from road24 import Traffic
from robust import journeys
from dynamics import encode
from work13 import enact
import bridgepg24 as schedule

def record(e,z):
    if not hasattr(e,'rack24'):
        w=e.rack24=schedule.Watch()
        w.patrol=w.lag=w.protected=w.store=w.cool=w.loop=0
        w.locked=-1;w.free=0;w.oldseat=None
        w.saved=0;w.tries24=0
    w=e.rack24
    w.watch(e.k,z,e.role)
    seat=(z[1-e.role]//4,z[3-e.role])
    w.lag=w.lag+1 if w.oldseat==seat else 1
    w.oldseat=seat
    w.cool=max(0,w.cool-1)
    w.store=max(0,w.store-1)
    if w.oldseat[0]==w.locked:
        w.free=0
    else:
        w.free+=1
    return w

def scramble(e,z,w,m,mode):
    k=e.k;i=e.role
    q,s,g,h,t,it=z[1-i],z[i],z[3-i],z[2+i],z[4],z[5]
    b=q//4
    if h==9 or w.t<6 or w.t>=391:return
    def touch(cells,wait=False):
        a=path(k,s,cells,b)[1]
        return (4 if wait and a==5 else a)
    def walk(cell,face=None):
        if cell!=s//4:return towards(k,s,cell,b)
        if face is not None and s%4!=face:return face
        return 4
    stock=dict(it)
    empty=tuple(c for c in k.counters if c not in stock)
    plates=tuple(c for c,x in it if x==5)
    food=tuple(c for c,x in it if x==3)
    if m==1:
        if w.locked==8 and w.free:
            if w.free>=12:w.locked=-1;return
            if h==5:
                if min(t)<=20:return
                return touch((12,)) if 12 not in stock else touch(empty)
            if h==1 and max(t)>20:return touch(k.onions+food)
            if h==3 and max(t)>20:return touch(tuple(c for c,a in zip(k.pots,t)if a>20))
            return
        if b!=8 or min(t)<=20 or g!=5:
            w.loop=0
            return
        if w.lag<(3 if mode in (1,3) else 8):return
        w.locked=b;w.loop+=1
        if h==3:
            no_center=tuple(c for c in empty if c!=12)
            return touch(no_center if no_center else empty)
        if h==1:
            if plates and mode in (2,3):return touch(plates)
            return touch(k.plates)
        period=26 if mode in (0,1)else 13
        if w.loop%period>=period-5 and w.loop>=period-5:
            if mode in (2,3) and w.loop<72:
                return walk(16,2)
            if not plates and 12 not in stock:return touch((12,))
            if plates:return walk(6,0)
        return touch(k.plates,True)
    if m==6:
        if w.locked==36 and w.free:
            if w.free>=16:w.locked=-1;return
            if h==1:return touch(k.plates)
            if h==3:return touch(empty)
            if h==5 and min(t)>20:
                if not plates:
                    return touch(tuple(c for c in (44,35,46)if c not in stock))
                w.locked=-1
            return
        if b==29 and g==3 and w.lag>=7 and max(t)>20 and not food and h!=3:
            if w.lag%29<21:
                if h==5 and min(t)<=20:return
                if h==5:return touch(empty)
                return walk(22,1)
        if b!=36 or h==5 or plates or g==9:
            w.loop=0
            return
        if w.lag<(3 if mode in (1,3)else 7):return
        if g==5 and w.lag<15:return
        if h==3 and min(t)>20 and max(t)>21 and w.loop<2 and mode in (0,1) and w.lag<13:return
        w.locked=b;w.loop+=1
        if h==3:
            if min(t)>20:return touch(empty)
            if 46 in empty and mode in (1,2,3):return touch((46,))
            if w.loop%29<18:return walk(38,2)
            return touch(empty)
        if min(t)<=20 and w.loop>19:
            if len(food)<3 and (w.loop//31)%2==0:return touch(k.onions)
            if w.loop%31>=22:return walk(29,3)
        if w.loop%36>=29 and w.loop>40:return walk(37,1)
        return walk(38,1 if w.loop%15<8 else 2)

def play(e,o,prior,m,mode):
    z=encode(e.k,o)
    w=record(e,z)
    a=scramble(e,z,w,m,mode%4)
    if a is None and mode>=4:
        weak=(w.hits[0]+2*w.hits[2])*20<w.t or w.since>=28 or w.lock>16
        if weak:w.drive=23
        if w.t>=10 and not w.coupon and (mode<8 or w.drive):
            a=schedule.run(e,z,w,o['remaining'],1)
    if a is None:
        w.sequence=()
        w.move=prior(e,o)
    else:
        e.hits24=getattr(e,'hits24',0)+1
        w.move=enact(e,a)
    return w.move

