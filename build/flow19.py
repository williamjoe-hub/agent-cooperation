"""Sparse long-horizon policy from an offline population response model."""
from functools import lru_cache
from switch14 import Match
from dynamics import encode
import numpy as np
@lru_cache(128)
def compass(k):
    table={}
    for c in k.floor:
        p=None
        for j,d in enumerate((-k.w,k.w,1,-1)):
            s=4*c+j
            if c+d in k.floor:
                if p is None:p=s
                table[s]=p
            else:table[s]=s
    return table
def lookup(k,z,i,book,kind):
    if len(z[5])>3:return
    co=compass(k)
    s=co[z[i]]
    q=z[1-i] if kind==2 else co[z[1-i]]
    items=0
    for c,h in reversed(z[5]):
        if h==9 or c>=128:return
        items=(items<<8)+c+128*(h==5)
    ts=z[4]
    code=(items<<34)|(s<<25)|(q<<16)|((z[i+2]//2)<<13)|((z[3-i]//2)<<10)|(ts[0]<<5)|(ts[1] if len(ts)>1 else 23)
    keys,moves,gaps,mass,num=book
    j=int(keys.searchsorted(np.uint64(code)))
    if j<len(keys) and int(keys[j])==code:
        return int(moves[j]),float(gaps[j]),float(mass[j]),int(num[j])
def respond(e,obs,old,m,kind,book):
    k,i=e.k,e.role
    z=encode(k,obs)
    if not hasattr(e,'match19'):e.match19=Match()
    r=e.match19
    r.update(k,z,i)
    if m<10:a=old(e,obs)
    else:a=None
    t=obs['step']
    def keep():
        return r.sent(old(e,obs) if a is None else a)
    if t>=375 and m not in (2,12):return keep()
    if r.repeat>3 or r.stall>=7 or (r.freeze>=27 and m not in (3,13)):return keep()
    rec=lookup(k,z,i,book,kind)
    if rec is None:return keep()
    b,gap,mass,num=rec
    variant=m%10
    if variant==2 and (num<2 or gap<.009 or mass<.86):return keep()
    if variant==3 and (gap<.022 or mass<.85):return keep()
    if variant==4 and num<3:return keep()
    if variant==5 and (gap<.004 or mass<.95):return keep()
    if variant==6 and r.n<12:return keep()
    if variant==7 and (r.n<12 or r.error()<.17):return keep()
    if r.repeat>=2 and r.last==b and b!=4:return keep()
    if b!=a:
        r.decisions+=1
        e.response.reset_motion();e.exchange.clear()
    return r.sent(b)

