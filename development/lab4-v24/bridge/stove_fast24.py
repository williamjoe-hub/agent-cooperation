"""Partitioned double-stove response using offline value iteration and observed progress."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from dynamics import encode

@lru_cache(maxsize=128)
def eligible(k):
    return (k.w==9 and not k.bridge and k.pots==(22,31) and k.onions==(9,14)
            and k.goals==(12,17) and k.plates==(39,41)
            and tuple(sorted(k.floor))==(10,16,19,20,21,23,24,25,28,29,30,32,33,34))

@lru_cache(maxsize=4)
def _load(root,side,mode):
    key=f'b{side}{mode}'
    with np.load(Path(root)/'stove24.npz',allow_pickle=False)as w:
        return tuple(w[key+x]for x in 'poia')

def action(root,side,mode,z,i,t):
    poses,offset,rows,digits=_load(root,side,mode)
    a=int(poses[0,z[i],z[2+i]])
    b=int(poses[1,z[1-i],z[3-i]])
    if mode==4:
        shelf=dict(z[5]).get(11 if not side else 15,1)
        if shelf in (3,5):a+=41*(shelf//2)
    idx=int(offset[a])+int(rows[a,b,z[4][0],z[4][1]])
    time=min(399-t,43 if mode==4 else 49)
    return (int(digits[idx,time//3])//(1,6,36)[time%3])%6

def _resolve(k,z,i):
    s,h=z[i],z[2+i]
    ts=z[4]
    raw=[p for p,u in zip(k.pots,ts)if u>20]
    cooked=[p for p,u in zip(k.pots,ts)if u<=20]
    if h==9:
        goal=min((c for c in k.goals if s in k.dist[c]),key=lambda c:k.dist[c][s])
    elif h==3 and raw:
        goal=min(raw,key=lambda p:k.dist[p][s]+4*ts[k.pots.index(p)])
    elif h==5 and cooked:
        goal=min(cooked,key=lambda p:max(k.dist[p][s],ts[k.pots.index(p)]+1))
    elif h==1:
        src=5 if cooked else 3
        dest=(k.plates if cooked else k.onions)+tuple(c for c,a in z[5]if a==src)
        goal=min((c for c in dest if s in k.dist[c]),key=lambda c:k.dist[c][s])
    else:
        stock=dict(z[5])
        candidates=[c for c in k.counters if s in k.dist[c] and c not in stock]
        if not candidates:return 4
        goal=min(candidates,key=lambda c:k.dist[c][s])
    return k.first[goal][s]

class _Progress:
    def __init__(self,z):
        self.prev=z
        self.stale=self.same=self.rescue=0
        self.rapid=self.strong=0
        self.chosen=None
        self.shared=False
        self.roamed=False

def decide(e,z,t):
    k,i=e.k,e.role
    side=int(z[i]//4%k.w>=k.w//2)
    h,ts=z[2+i],z[4]
    if not hasattr(e,'stove_progress24'):e.stove_progress24=_Progress(z)
    p=e.stove_progress24
    prev=p.prev
    p.stale=p.stale+1 if ts==prev[4] else 0
    p.same=p.same+1 if prev[i]==z[i] and h==prev[i+2] else 0
    p.prev=z
    # Feeding the upper burner can be done without leaving the tile
    # between it and the onion dispenser. A detour during the opening or
    # a split batch calls for coordinated choices from both cooks.
    if 3<=t<9 and z[1-i]//4!=23:p.roamed=True
    if t>=10 and not hasattr(p,'opened'):
        p.opened=True
    if t==10 and (p.roamed or ts[1]<23 or ts[0]==23 or ts[0]<=20):p.shared=True
    if z[3-i] in (5,9):p.shared=True
    if t<10:return None
    prob=e.sense24.prob
    if side:
        # The fast right station should keep feeding onions if the opposite
        # cook is already collecting two soups early without our assistance.
        if p.chosen is None:
            if t<=55:p.rapid+=int(prev[3-i]==9 and z[3-i]==1)
            if t<22:return None
            high=prob[6]>.18 or sum(prob[:3])>.34
            p.strong+=int(high)
            if p.stale>=21:p.chosen=2
            elif (55<=t<=110 and not high and p.rapid<2 and p.strong<=13):p.chosen=4
            else:return None
        mode=p.chosen
    else:
        # A partner who continually feeds the pots leaves the entire service
        # route to us. Keep the existing dispatcher until they also collect
        # a plate or soup, unless both stations have stopped making progress.
        if not p.shared:
            if p.stale<26:return None
            p.shared=True
        mode=2 if prob[6]>.5 else 4
    wrong=h==3 and max(ts)<=20 or h==5 and min(ts)>20
    if p.stale>19 or wrong and p.stale>=6 and p.same>=3:p.rescue=7
    if p.rescue>0:
        p.rescue-=1
        return _resolve(k,z,i)
    return action(e.root24,side,mode,z,i,t)

def choose(e,obs,old):
    if not eligible(e.k):return old(e,obs)
    z=encode(e.k,obs)
    u=decide(e,z,400-obs['remaining'])
    return old(e,obs) if u is None else u
