"""Identify asymmetric workload in a new kitchen and abandon an unproductive role."""
from work13 import area,enact
from track25 import entry
from waves26 import Coast,TIMES
from roam26 import Roam
from forkact25 import choose
from sprout25 import load
from functools import lru_cache

@lru_cache(128)
def available(k):
    if k.bridge or k.feed or len(k.onions)!=1 or len(k.plates)!=1 or len(k.goals)!=1:return -1
    return area(k)
def assign(k,who,a,w,t,p,v):
    rule,bc,warm=map(float,p)
    low=min(w.bad)
    if w.strong(6)or low<max(2,.105*t):return
    jam=(w.dry>=25 or w.nochange>=23 or w.pause>7 or w.still>=12)
    if who==3:
        if v==1 and warm>.72 or v==2 and (warm>.91 and t>=14 or jam and warm>.53):
            return '3360',1
        if v==3 and warm>.86 and (t>=21 or jam):return '3680',1
        if v==4 and (warm>.92 and t>=21 or jam and warm>.64):return 'delta',1
    if who==1 and (w.dry>=32 or t>60 and not (w.stats[0][4]+w.stats[1][4])):
        if v==1 or warm>.43:return '2240',1
    if who==0 and warm>.49 and (w.jams>.19*t and t>=14 or w.nochange>24 or w.dry>=27):
        return '4150',0
def act(e,o,old,weights,version=1):
    k=e.k;who=available(k)
    if who not in (0,1,3)or not e.response.unseen:return old(e,o)
    if getattr(e,'coast_end26',False):return old(e,o)
    w,z=entry(e,o);t=o['step'];i=e.role
    if not hasattr(e,'coast26'):
        e.coast26=Roam(k,z,i)
        e.coast26.signal=Coast()
    a=e.coast26
    if t:a.note(z,w.last,t)
    if not getattr(a,'role26',None):
        if t>TIMES[-1]:
            e.coast_end26=True
            return old(e,o)
        a.signal.watch(k,z,i,t,w,weights('moves'))
        if t in TIMES and not e.active:
            p=a.signal.posterior(k,z,i,t,w,weights('class'))
            hit=assign(k,who,a,w,t,p,version)
            if hit:
                a.role26,a.shake=hit
                a.first=t;a.pick=-1
                a.sold=w.stats[0][4]+w.stats[1][4]
                e.debug26={'at':int(t),'p':list(map(float,p))}
    if not e.active and getattr(a,'role26',None):
        length=t-a.first
        if length>=12 and (w.dry>=42 or w.pause>=10 or w.blocked>=7 or length>=90 and w.stats[0][4]+w.stats[1][4]==a.sold and w.dry>=24):
            e.coast_end26=True
            return old(e,o)
        u=choose(a,z,t,load(weights(a.role26)),a.shake)
        e.hits26=getattr(e,'hits26',0)+1
        return w.sent(e,enact(e,u),9)
    return w.sent(e,old(e,o),0)
def trial(e,o,old,version,more):
    from pathlib import Path
    d=Path(__file__).parent
    def weights(n):
        if n=='moves':return d/'clues/moves.npz'
        if n=='class':return d/'clues/coast64.npz'
        if n=='delta':return d/'act/delta'/('net'+str(more[0])+'.npz')
        return d/'act/straitplus'/f'net{n}.npz'
    return act(e,o,old,weights,version)
