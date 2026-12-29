"""Protect kitchen service during a partner handover. All state resets each episode."""
from functools import lru_cache
from work13 import area,enact
from track25 import entry
from waves26 import Coast,TIMES
from roam26 import Roam
from forkact25 import choose
from sprout25 import load

@lru_cache(128)
def family(k):
    if len(k.onions)!=1 or len(k.pots)!=2 or len(k.plates)!=1 or len(k.goals)!=1:return -1
    return area(k)

@lru_cache(256)
def reversepath(k,x,y):
    # Follow the other arc all the way to the blocked cook's free side.
    ends={y+d for d in (-k.w,k.w,1,-1)if y+d in k.floor}
    if len(ends)!=2:return ()
    found=[];seen={x};q=[(x,())]
    for c,path in q:
        if c in ends:found.append(path)
        for a,d in enumerate((-k.w,k.w,1,-1)):
            v=c+d
            if v!=y and v in k.floor and v not in seen:
                q.append((v,path+(a,)));seen.add(v)
    if len(found)!=2:return ()
    p=max(found,key=len)
    return p if len(p)>3 else ()

def sidestep(a,k,z,i,w,t):
    y=z[1-i]//4;h=z[3-i]
    if w.still<11 or w.nochange<11 or w.dry<14:
        a.change_path=()
        return
    if getattr(a,'change_path',())and a.obstacle==(y,h):
        u=a.change_path[0];a.change_path=a.change_path[1:]
        return u
    if w.dry<27 or w.still<19 or t-a.changed<49 or t>368:return
    if z[2+i] in (5,9):return
    if h==3 and max(z[4])<=20 or h==5 and min(z[4])>20 or w.still>40:
        if w.still<28 and not any(abs(y-c)in (1,k.w)for c in k.plates+k.pots+k.goals+k.onions):return
        path=reversepath(k,z[i]//4,y)
        if path:
            a.changed=t;a.change_path=path[1:];a.obstacle=(y,h)
            return path[0]

def assign(k,m,a,w,t,p,v):
    rule,bc,warm=map(float,p)
    low=min(w.bad)
    if w.strong(6)or low<max(2,.105*t):return
    jam=w.dry>=26 or w.nochange>=23 or w.pause>7 or w.still>=12
    if m==3:
        if warm>(.72 if v==1 else .9) and (v==1 or t>=14) or v>=2 and jam and warm>.55:
            return '3360',1
    if m==1:
        gap=w.dry>=32 or t>60 and w.dry>=12 and not (w.stats[0][4]+w.stats[1][4])
        if gap and (warm>.49 or bc<.42 and rule<.19):return '2240',1
    if m==0 and warm>.49 and (w.jams>.19*t and t>=14 or w.nochange>24 or w.dry>=27):
        return '4150',0

def act(e,o,old,weights,version=1):
    k=e.k;m=family(k)
    if m not in (0,1,3)or not e.response.unseen:return old(e,o)
    if getattr(e,'coast_end26',False)and m!=1:return old(e,o)
    w,z=entry(e,o);t=o['step'];i=e.role
    if not hasattr(e,'coast26'):
        e.coast26=Roam(k,z,i)
        e.coast26.signal=Coast()
        e.coast26.changed=-60
    a=e.coast26
    if t:a.note(z,w.last,t)
    if not getattr(a,'role26',None) and not getattr(e,'coast_end26',False):
        if t>TIMES[-1]:e.coast_end26=True
        else:
            a.signal.watch(k,z,i,t,w,weights('moves'))
            if t in TIMES and not e.active:
                p=a.signal.posterior(k,z,i,t,w,weights('class'))
                hit=assign(k,m,a,w,t,p,version)
                if hit:
                    a.role26,a.shake=hit
                    a.first=t;a.pick=-1
                    a.sold=w.stats[0][4]+w.stats[1][4]
    if m==1 and not e.active and not w.strong(6):
        diff=sidestep(a,k,z,i,w,t)
        if diff is not None:
            a.pick=-1
            if hasattr(e,'rivers25'):e.rivers25.route.clear()
            return w.sent(e,enact(e,diff),10)
    if not e.active and getattr(a,'role26',None):
        length=t-a.first
        if length>=12 and (w.dry>=42 or w.pause>=10 or w.blocked>=7 or length>=90 and w.stats[0][4]+w.stats[1][4]==a.sold and w.dry>=24):
            a.role26=None;e.coast_end26=True
            if hasattr(e,'rivers25'):del e.rivers25
        else:
            u=choose(a,z,t,load(weights(a.role26)),a.shake)
            return w.sent(e,enact(e,u),9)
    return w.sent(e,old(e,o),0)

def trial(e,o,old,version,more):
    from pathlib import Path
    d=Path(__file__).parent
    def weights(n):
        if n=='moves':return d/'clues/moves.npz'
        if n=='class':return d/'clues/coast64.npz'
        return d/'act/straitplus'/f'net{n}.npz'
    return act(e,o,old,weights,version)

