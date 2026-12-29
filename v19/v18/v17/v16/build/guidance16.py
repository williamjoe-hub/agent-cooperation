"""Gate physical moves using two policies trained across layouts on different populations."""
import numpy as np
from memory16 import Evidence,features
from switch14 import actor
from dynamics import encode
def decide(e,obs,mode,nets,old):
    if not hasattr(e,'history16'):e.history16=Evidence()
    k,i,t=e.k,e.role,obs['step']
    z=encode(k,obs)
    r=e.history16
    r.update(k,z,i)
    if r.n>=15 and (r.freeze>=16 or r.quiet>25 or r.stall>=5 or r.clash>=2 or r.repeat>=3):
        r.until=t+24
    if r.n<15 or r.error()<.2 or obs['remaining']<22 or (mode==2 and getattr(r,'until',0)<t):
        if r.mode:e.response.reset_motion();e.exchange.clear();r.mode=False
        return r.sent(old(e,obs))
    x,b=features(k,z,i,r,t)
    va=actor(x,nets[0])+b
    vb=actor(x,nets[1])+b
    v=(va+vb)*.5
    if r.repeat>=2 and not(z[i+2]==5 and 0<min(z[4])<20 and r.freeze<22):
        if v.argmax()==r.last:v[r.last]-=min(13,2.4*r.repeat)
    a=int(v.argmax())
    if mode>=3:
        orig=old(e,obs)
        if a==orig:return r.sent(orig)
        if mode==3:
            use=(va.argmax()==vb.argmax()==a and min(va[a]-va[orig],vb[a]-vb[orig])>=2.6 and
                 (z[i+2]!=9 or r.stall>=3) and r.repeat<2)
        elif mode==4:
            use=(z[i+2]!=9 and (getattr(r,'until',0)>=t or r.held>=15) and v[a]-v[orig]>=1.5)
        elif mode==5:
            use=(z[i+2]!=9 and r.held>=10 and v[a]-v[orig]>=2.5 and r.repeat<3)
        elif mode==6:
            use=(r.stall>3 or r.clash>0 or r.repeat>=2) and v[a]>v[orig]
        if not use:return r.sent(orig)
        e.response.reset_motion();e.exchange.clear()
    r.mode=True
    return r.sent(a)
