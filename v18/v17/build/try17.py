"""Development-only trials for offline policy improvement."""
from memory16 import Evidence,features,actor
from dynamics import encode
from responder import encode_key
import numpy as np
def graph_pick(t,z,i):
    if t is None:return
    key=encode_key(z,i)
    if key<0:return
    key=key&((1<<60)-1)
    keys,moves,margin,visits=t
    j=keys.searchsorted(np.uint64(key))
    if j<len(keys) and int(keys[j])==key:
        return int(moves[j]),int(margin[j]),int(visits[j])

def run(e,obs,m,nets,tables,old):
    k,i=e.k,e.role
    if not hasattr(e,'new17'):e.new17=Evidence()
    r=e.new17
    z=encode(k,obs)
    r.update(k,z,i)
    a=old(e,obs)
    t=obs['step']
    if r.n<11 or t>=380:return r.sent(a)
    err=r.error()
    if m>=10 and m<20:
        g=m%10
        if g>=6:
            if err>.126 or r.n<15:return r.sent(a)
            j=0
        else:
            if err<.18:return r.sent(a)
            j=1 if g in (0,1) else 2 if g in (2,3) else 1+int(err>.36)
        alt=graph_pick(tables[j],z,i)
        if not alt or r.repeat>2 or r.stall>=5:return r.sent(a)
        b,d,f=alt
        if g in (1,3,5,7) and (d<14 or f<3):return r.sent(a)
        if g==8 and d<35:return r.sent(a)
    elif m>=20:
        from tactics17 import tactic
        b=tactic(e,r,k,z,i,m,t,a)
        if b is None:return r.sent(a)
    else:
        if err<.192 or r.n<15:return r.sent(a)
        x,bias=features(k,z,i,r,t)
        v=actor(x,nets[0])+bias
        u=actor(x,nets[-1])+bias
        w=v if m==1 else u if m==2 else .5*(v+u)
        if m==4:w+=np.eye(6,dtype='f')[a]*1.9
        if m==5:w+=np.eye(6,dtype='f')[a]*4.2
        if m==7:
            w=.3*v+.7*u if err<.32 else .7*v+.3*u
        if m==8 and (r.clash<1 and r.held<14 and r.idle<6 and r.stall<3):return r.sent(a)
        if r.repeat>=2 and not(z[2+i]==5 and 0<min(z[4])<20 and r.freeze<22):
            if w.argmax()==r.last:w[r.last]-=min(13,2.4*r.repeat)
        b=int(w.argmax())
        if m in (6,9) and (v.argmax()!=u.argmax()or min(u[b]-u[a],v[b]-v[a])<(2.6 if m==6 else .75)):return r.sent(a)
        if r.repeat>3 or r.stall>=6 or r.freeze>=27:return r.sent(a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)
