"""Select a stochastic response using only progress within this episode."""
from dynamics import encode
from flow19 import compass
from belief20 import Belief
from detect20 import evidence
import numpy as np
from functools import lru_cache
def state_key(k,z,i,kind):
    if len(z[5])>3:return
    co=compass(k);s=co[z[i]]
    q=co[z[1-i]] if kind==1 else z[1-i]
    packed=0
    for p,h in reversed(z[5]):
        if h==9 or p>127:return
        packed=(packed<<8)+p+128*(h==5)
    return (packed<<34)|(s<<25)|(q<<16)|((z[2+i]//2)<<13)|((z[3-i]//2)<<10)|(z[4][0]<<5)|23
def lookup(book,key,h):
    if key is None or book is None:return
    keys,moves=book
    if 0<h<=94 and key<(1<<50):
        stamp=key|(h<<57)
        j=int(keys.searchsorted(np.uint64(stamp)))
        if j<len(keys) and int(keys[j])==stamp:return int(moves[j])
    j=int(keys.searchsorted(np.uint64(key)))
    if j<len(keys)and int(keys[j])==key:return int(moves[j])

def choose(e,obs,old,config,mode=4):
    if not hasattr(e,'watch22'):e.watch22=Belief()
    r=e.forecast=e.watch22
    z=encode(e.k,obs)
    r.update(e.k,z,e.role)
    def keep():return r.sent(old(e,obs))
    if r.stall>=7 or r.repeat>=4 or r.freeze>=24:return keep()
    style=min(range(3),key=r.mistake.__getitem__)
    tag='bring' if style==1 else 'cool'
    if mode==1:tag="macro"
    if mode==2:tag="cool"
    if mode==3:tag="bring"
    if mode>=4:
        if r.n<9:return keep()
        if r.error()>.115:
            if mode==5:return keep()
            tag="macro"
    u=lookup(config[1][tag],state_key(e.k,z,e.role,int(tag=='macro')),obs['remaining'])
    if u is None or r.repeat>=2 and r.last==u and u!=4:return keep()
    r.decisions+=1
    e.exchange.clear()
    e.response.reset_motion()
    return r.sent(u)
