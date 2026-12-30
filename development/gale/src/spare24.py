"""Resolve opposing flows using a short reservation and a physical path to a passing bay."""
from river24 import *
from work13 import area
import road24 as roads
import river24 as bends

def occupy(k,z,i,r,a):
    q=z[1-i]
    d=k.moves[z[i]][a]//4
    if d==q//4:return 2
    if d==z[i]//4:return 0
    if d==k.moves[q][q%4]//4:return 1
    if r.pred.get((q,z[3-i]),{}).get(d,0)>1:return 1
    return 0

def pressure(k,z,i,w):
    o=w.prev;w.observe(k,z,i)
    if o is None:
        w.rescue=0;w.bay=[];w.forced=False;w.shared=False
        w.fifo=[];w.anti={};w.cross=None;w.avoid=0
        return
    w.shared=bool(w.clash and k.moves[o[i]][w.move]//4!=o[1-i]//4)
    w.fifo.append((z[i]//4,z[i+2]))
    if len(w.fifo)>20:w.fifo.pop(0)
    w.rescue=max(0,w.rescue-1)
    w.avoid=max(0,w.avoid-1)
    if not w.since or not w.last:
        w.anti.clear()
    else:
        b=(z[i]//4,z[1-i]//4)
        w.anti[b]=w.anti.get(b,0)+1
    w.spin=w.anti.get((z[i]//4,z[1-i]//4),0)

def maneuver(k,z,i,w,steps=6):
    s,q=z[i],z[1-i]
    a=escape(k,s,z[2+i],z[4],z[5],q)
    if not a:return
    a=a[:steps]
    w.bay=[]
    for b in a:
        w.bay.append((s//4,b))
        s=k.moves[s][b]
    w.rescue=steps+5
    w.seq=[]
    return w.bay.pop(0)[1]

def decide(e,z,w,h,variant):
    k=e.k;i=e.role
    if w.t<5:return
    s,q,x,y,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if w.shared and w.clash>=2:
        w.seq=[];w.bay=[]
        return 4
    if w.bay:
        p,a=w.bay.pop(0)
        if p==s//4 and k.moves[s][a]//4!=q//4 and not w.clash and w.since:
            return a
        w.bay=[]
    if variant==4:return
    rule=min(w.err)<=w.epoch*.094
    if rule and w.dry<33 and w.still<25:return
    # When an object changed hands the preceding inference about the lane is stale.
    weak=(w.hits[0]+w.hits[1]+w.hits[2]) * 29<w.t
    long=w.held>=22 and (w.dry>=13 or w.lock>=10 or w.since>=38)
    parked=w.still>=11 and w.held>=10 and (w.dry>=7 or w.lock>=8 or w.clash)
    jam=w.slow>=9 or w.clash>=3 or w.spin>=5 and w.dry>=10 and w.last>=10
    if w.mode and (not w.since or w.t>=w.expires and w.since<38):
        w.mode=0;w.seq=[]
    if not w.mode:
        if variant==0 and not (parked or long or jam):return
        if variant==1 and not ((parked and w.still>=15) or (long and weak) or jam):return
    if k.ring:
        if jam and not w.rescue and w.since>=10 and w.last>=9:
            a=maneuver(k,z,i,w,9)
            if a is not None:return a
        return bends.choose(e,z,w,h,2 if variant!=3 else 1)
    zone=area(k)
    if zone==0:
        if variant!=2 and not (parked or long or w.mode or jam or weak and w.since>=32):return
        return roads.attempt(e,z,w,h,1 if variant==1 else 0)
    if not (w.mode or parked or long or jam):return
    if jam and not w.rescue and w.last>=9 and w.since>=10:
        a=maneuver(k,z,i,w,6)
        if a is not None:return a
    if zone==3 or variant==3:
        if not w.mode and not jam and not (weak and w.held>=35 or w.still>=30):return
    if w.still>=9 and not w.clash and w.last<=6 and w.dry<12 and w.lock<8:return
    return bends.choose(e,z,w,h,1 if variant!=2 else 0)

def take(e,o,orig,last,mode):
    if not hasattr(e,'traffic24'):e.traffic24=Traffic()
    w=e.traffic24;k=e.k
    z=encode(k,o);pressure(k,z,e.role,w)
    u=decide(e,z,w,o['remaining'],mode)
    if u is not None:
        e.uses24=getattr(e,'uses24',0)+1
        w.move=enact(e,u)
    else:
        w.seq=[];w.move=last.choose(e,o,orig)
    return w.move

