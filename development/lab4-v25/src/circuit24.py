"""Finite-horizon receiving on a three-slot shared counter."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from dynamics import encode

def eligible(k):
    return (k.w==5 and k.pots==(3,9) and k.bridge==(7,12,17)
            and k.onions==(5,10) and k.goals==(23,) and k.plates==(15,) and len(k.floor)==6)

@lru_cache(maxsize=2)
def _book(root,i):
    prefix=f'r{i}'
    with np.load(Path(root)/'circuit24.npz',allow_pickle=False)as w:
        return tuple(w[prefix+s]for s in 'poia')

def decide(root,k,z,i,t):
    poses,offsets,rows,digits=_book(root,i)
    stock=dict(z[5])
    if any(stock.get(c)==9 for c in k.bridge):return catch(k,z,i,t)
    idx=stock.get(7,1)//2+3*(stock.get(12,1)//2)+9*(stock.get(17,1)//2)
    x=int(poses[0,z[i],z[i+2]])
    y=int(poses[1,z[1-i],z[3-i]])
    code=int(rows[x,y,idx,z[4][0],z[4][1]])
    if code==0:return catch(k,z,i,t)
    time=min(399-t,42)
    u=(int(digits[int(offsets[x])+code-1,time//3])//(1,6,36)[time%3])%6
    # Some suppliers wait until the receiver frees a shelf before moving.
    # A second onion already in stock makes immediate collection worthwhile.
    if (u==4 and z[i+2]==1 and min(z[4])>20 and z[i]%4==3
            and stock.get(z[i]//4-1)==3 and sum(v==3 for c,v in z[5])>=2):
        return 5
    return u

def choose(e,obs,old):
    if not eligible(e.k):return old(e,obs)
    z=encode(e.k,obs)
    if z[e.role] in e.k.feed:return old(e,obs)
    return decide(e.root24,e.k,z,e.role,400-obs['remaining'])

def catch(k,z,i,t):
    s,h=z[i],z[i+2]
    raw=[p for p,v in zip(k.pots,z[4])if v>20]
    cooked=[p for p,v in zip(k.pots,z[4])if v<=20]
    plate=bool(cooked and (min(z[4])<=8 or not raw or t>=376))
    have=[c for c,h in z[5] if c in k.bridge and h==(5 if plate else 3)]
    if h==9:return k.first[23][s]
    if h==3 and raw:return k.first[min(raw,key=lambda p:k.dist[p][s]+4*z[4][k.pots.index(p)])][s]
    if h==5 and cooked:return k.first[min(cooked,key=lambda p:k.dist[p][s]+z[4][k.pots.index(p)])][s]
    if h==1 and have:return k.first[min(have,key=lambda p:k.dist[p][s])][s]
    if h!=1:
        slots=dict(z[5])
        free=[c for c in k.bridge if c not in slots]
        if free:return k.first[min(free,key=lambda p:k.dist[p][s])][s]
    return 4
