"""Choose a compatible action policy given observations of this partner in this game."""
from functools import lru_cache
from dynamics import encode
from signals23 import Trace
from service22 import state_key,lookup
import numpy as np
@lru_cache(1)
def load(p):
    out={}
    with np.load(p,allow_pickle=False)as data:
        net=tuple(data['w'+str(l)]for l in range(4))
        for key in data.files:
            if not key.startswith('map'):continue
            t=key[3:]
            oracle=data['seen'+t],data['freq'+t]
            books={n.split('_')[1]:(data[n],data['a'+n[1:]])for n in data.files if n.startswith('k'+t+'_')}
            out[tuple(map(tuple,data[key]))]=(int(t),net,oracle,books)
    return out
def apply(r,k,z,i,h,tag,bags):
    key=state_key(k,z if len(z[4])==2 else z[:4]+((z[4][0],23),z[5]),i,int(tag=='macro'))
    return lookup(bags.get(tag),key,h)
def choose(e,obs,old,config):
    m,net,oracle,books=config
    if not hasattr(e,'det23'):e.det23=Trace()
    r=e.det23
    i=e.role;k=e.k;z=encode(k,obs)
    r.observe(k,z,i,oracle)
    def keep():
        return r.sent(old(e,obs))
    def send(u):
        r.decisions+=1
        e.exchange.clear()
        e.response.reset_motion()
        return r.sent(u)
    if r.n<10:return keep()
    rule,pose,direct,pg=r.predict23(m,net)
    if m in (1,4,6,9):
        # Reject isolated posterior spikes. Losing a few steps is cheaper than
        # interfering with a stable division of work.
        mode=1 if pg<=.045 and pose+direct>=.92 else 2 if rule>=.86 and pg<.04 else 0
        if mode==getattr(r,'current23',None):
            r.consensus23+=1
        else:
            r.current23=mode
            r.consensus23=1
        if not mode or r.consensus23<7:return keep()
    if r.stall>=6 or r.repeat>=4 or r.freeze>=24:return keep()
    if m==9 and getattr(e,"tick23",0)>0:return keep()
    if pg<=.12 and pose+direct>=.75:
        tag='motion' if direct>pose and m!=0 else 'macro'
        u=apply(r,k,z,i,obs['remaining'],tag,books)
    elif m in (1,6) and rule>=.62 and r.n>=12:
        if r.mistake[1]+1<min(r.mistake[0],r.mistake[2]):return keep()
        key=state_key(k,z,i,0)
        if key is None:return keep()
        u=lookup(books['long'],key|(obs["remaining"]<<55),0) if key<(1<<50) else None
        if u is None:u=lookup(books['long'],key,0)
    else:return keep()
    if u is None or (r.repeat>=2 and r.last==u and u!=4):return keep()
    return send(u)

