"""Public two-stove corridor response module.

An offline sparse MDP solves the sequencing problem with different navigation
priors. The fallback is the complete frozen V22-S policy. No teammate identity
or seed is available to the dispatcher.
"""
from dynamics import encode
from detect20 import compass,evidence
from belief20 import Belief
from functools import lru_cache
import numpy as np

@lru_cache(2)
def load(path):
    with np.load(path,allow_pickle=False) as data:
        return {k[2:]:(data[k],data['a_'+k[2:]]) for k in data.files if k.startswith('k_')}

@lru_cache(2)
def pose_map(k):
    # All directions pointing to open floor on a tile have the same cost
    # for initiating a new move. Keep facings at relevant interactive sites.
    normal=compass(k)
    free={s:4*(s//4)+next(a for a,v in enumerate(n[:4]) if v//4!=s//4)
          for s,n in k.moves.items()}
    offsets=(-k.w,k.w,1,-1)
    front={s:s//4+offsets[s%4] for s in k.moves}
    return normal,free,front

def key(k,z,i,simplify_other):
    if len(z[5])>3:return
    s,q,h,g=z[i],z[1-i],z[2+i],z[3-i]
    normal,free,front=pose_map(k)
    c=front[s]
    if c in k.floor:s=normal[s]
    elif c in k.counters:
        # Interior shelves can be reached from two different rooms.
        useful=c in (12,21,30,39,14,23,41)
        if not ((h==1 and any(t==c for t,v in z[5])) or
                ((h==3 or g!=1) and useful) or
                (h==5 and min(z[4])>20)):
            s=free[s]
    elif not ((h==1 and (c in k.onions or c in k.plates)) or
              (h==9 and c in k.goals) or (h in (3,5) and c in k.pots)):
        s=free[s]
    if simplify_other:q=normal[q]
    pack=0
    for t,v in reversed(z[5]):
        if v==9:return
        pack=256*pack+t+128*(v==5)
    return (pack<<34)|(s<<25)|(q<<16)|((h>>1)<<13)|((g>>1)<<10)|(z[4][0]<<5)|z[4][1]

def lookup(book,value):
    if value is None or book is None:return
    states,moves=book
    j=int(states.searchsorted(np.uint64(value)))
    if j<len(states) and int(states[j])==value:return int(moves[j])


from likelihood24 import Est

def decide(e,r,prob):
    t=e.room_like24
    n=t.n
    if n<6 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:
        return
    a,b,d=t.cum[3:]
    best=max(a,b,d)
    if best-max(t.cum[:3])<3.0:
        return
    # A confident vote for the incumbent family keeps the original schedule.
    if n>15 and (best/n<-1.25 or r.error()>.47):
        return
    if r.clan==2 and r.prob[2]>max(r.prob[:2])+1.5 and r.error()>.33:
        return
    if prob is not None and r.n>24 and prob[6]>.86:
        return
    return 'direct' if d>max(a,b) else 'pose'

def choose(e,obs,old,book,prob=None):
    if e.active or e.config22 is None or e.config22[0]!=9:
        return old(e,obs)
    k=e.k
    i=e.role
    z=encode(k,obs)
    if not hasattr(e,'room_r24'):
        e.room_r24=Belief()
        e.room_like24=Est()
    r=e.room_r24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    # Most information arrives while the partner still has several viable
    # goals. Continue sampling long enough to resolve noisy first turns.
    if r.n<100 or (r.n<260 and r.n%3==0):
        e.room_like24.obs(k,r.old,z,i,r.last,obs['step'])
    r.update(k,z,i)
    r.infer(coef)
    label=decide(e,r,prob)
    if label is not None:
        value=key(k,z,i,label=='pose')
        u=None
        if value is not None and value<1<<57 and 0<obs['remaining']<=94:
            u=lookup(book.get(label+'_finish'),value|(obs['remaining']<<57))
        if u is None:
            u=lookup(book.get(label),value)
        if u is not None and not (u==r.last and u!=4 and r.repeat>=3):
            e.response.reset_motion()
            e.exchange.clear()
            return r.sent(u)
    return r.sent(old(e,obs))


