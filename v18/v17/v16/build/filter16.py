"""Override the base action only when independent models agree with a large margin."""
from memory16 import Evidence,features
from switch14 import actor
from dynamics import encode

def adjust(e,obs,nets,old):
    if not hasattr(e,'guide16'):e.guide16=Evidence()
    k,i,t=e.k,e.role,obs['step']
    z=encode(k,obs)
    r=e.guide16
    r.update(k,z,i)
    original=old(e,obs)
    if (r.n<15 or r.error()<.2 or obs['remaining']<22 or r.repeat>=2 or
            (z[i+2]==9 and r.stall<3)):
        return r.sent(original)
    x,b=features(k,z,i,r,t)
    selected=None
    for net in nets:
        v=actor(x,net)+b
        a=int(v.argmax())
        if (a==original or v[a]-v[original]<2.6 or
                (selected is not None and selected!=a)):
            return r.sent(original)
        selected=a
    e.response.reset_motion()
    e.exchange.clear()
    return r.sent(selected)
