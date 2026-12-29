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
def choose(e,obs,old,config,mode=1):
    m,net,oracle,books=config
    if not hasattr(e,'det23'):e.det23=Trace()
    r=e.det23
    i=e.role;k=e.k;z=encode(k,obs)
    r.observe(k,z,i,oracle)
    def keep():return r.sent(old(e,obs))
    def send(u):
        r.decisions+=1
        e.exchange.clear()
        e.response.reset_motion()
        return r.sent(u)
    if r.n<10:return keep()
    rule,pose,direct,pg=r.predict23(m,net)
    if r.stall>=6 or r.repeat>=4 or r.freeze>=24:return keep()
    if mode==1 and (pg>.12 or pose+direct<.75):return keep()
    if mode==2 and pg>.4:return keep()
    tag='motion' if direct>pose and m!=0 else 'macro'
    if mode==2 and rule>.56:tag='bring' if r.mistake[1]==min(r.mistake)else 'cool'
    if mode==3:tag='macro'
    if mode==4:tag='motion'
    if mode==5:tag='actor'
    if mode==6 and (pg>.01 or pose+direct<.97 or r.n<23):return keep()
    if mode==7 and (pg>.02 or pose+direct<.93 or r.n<16):return keep()
    if mode in (8,9,10,11):
        tag="robust"
        if mode!=8 and pg<.80:return keep()
        if mode==10 and not (r.overdue>=20 or r.pause18>=72 or r.stall>=4 or r.flat>32 or getattr(r,"exit23",0)>r.n):return keep()
        if mode==10 and r.flat>32:r.exit23=r.n+30
        if mode==11 and (r.clan==1 or r.error()<.29 or r.n<45):return keep()
    if mode in (12,13):
        if mode==12 and (rule<.62 or r.n<12):return keep()
        tag="long"
        if r.mistake[1]+1<min(r.mistake[0],r.mistake[2]):return keep()
        key=state_key(k,z,i,0)
        if key is None:return keep()
        u=lookup(books.get(tag),key|(obs["remaining"]<<55),0) if key<(1<<50) else None
        if u is None:u=lookup(books.get(tag),key,0)
    else:u=apply(r,k,z,i,obs['remaining'],tag,books)
    if u is None or (r.repeat>=2 and r.last==u and u!=4):return keep()
    return send(u)

