"""Choose actions from paired rollouts and observable partner behaviour."""
from memory16 import Evidence,features,actor,weights
from dynamics import encode
from work13 import area
from transfer8 import eligible
import shelves17
import lane17
import stock17
from relief17 import bypass
import numpy as np

def load(path):
    table={}
    with np.load(path,allow_pickle=False) as data:
        for tag in data.files:
            if not tag.startswith('mode'):continue
            n=tag[4:]
            mode=int(data[tag])
            key=data['key'+n]
            key=int(key) if key.ndim==0 else tuple(map(tuple,key))
            unpack=shelves17.load if mode==60 else weights
            table[key]=(mode,tuple(unpack(data[s]) for s in ('net'+n+'_0','net'+n+'_1') if s in data))
    return table

def select(e,obs,table):
    board=tuple(map(tuple,obs['objects']))
    if board in table:return table[board]
    k=e.k
    if e.response.unseen and len(k.pots)==2:
        if k.bridge and k.feed and len(k.bridge)<=7:return table.get(-1)
        if eligible(k):return table.get(area(k))
    return None

def choose(e,obs,old):
    a=act(e,obs,old)
    mode=e.config17[0]
    if mode==60:
        r=e.watch
        b=stock17.clear(r,e.k,encode(e.k,obs),e.role,obs['step'],2)
    elif mode in (41,42):
        r=e.new17
        b=bypass(r,e.k,encode(e.k,obs),e.role,obs['step'],1 if e.config17[0]==41 else 4)
    else:return a
    if b is not None and b!=a:
        r.last=b
        e.response.reset_motion()
        e.exchange.clear()
        return b
    return a

def act(e,obs,old):
    m,nets=e.config17
    if m==41:m=4
    if m==42:m=6
    if m==60:return shelves17.choose(e,obs,6,nets,old)
    k,i=e.k,e.role
    if not hasattr(e,'new17'):e.new17=Evidence()
    r=e.new17
    z=encode(k,obs)
    r.update(k,z,i)
    a=old(e,obs)
    t=obs['step']
    if r.n<11 or t>=380:return r.sent(a)
    if m==39:
        b=lane17.clear(r,k,z,i,m,t,a)
        if b is None:return r.sent(a)
    else:
        if r.error()<.192 or r.n<15:return r.sent(a)
        x,bias=features(k,z,i,r,t)
        v=actor(x,nets[0])+bias
        if m==1:w=v
        else:
            u=actor(x,nets[1])+bias
            w=.5*(v+u)
        if m==4:w[a]+=1.9
        if r.repeat>=2 and not(z[2+i]==5 and 0<min(z[4])<20 and r.freeze<22):
            if w.argmax()==r.last:w[r.last]-=min(13,2.4*r.repeat)
        b=int(w.argmax())
        if m==6 and (v.argmax()!=u.argmax() or min(u[b]-u[a],v[b]-v[a])<2.6):return r.sent(a)
        if r.repeat>3 or r.stall>=6 or r.freeze>=27:return r.sent(a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)
