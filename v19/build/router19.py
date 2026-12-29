from drive19 import drive
from flow19 import lookup
from sign19 import Record
import numpy as np
def route(e,obs,old,m,extra,r,z):
    k,i=e.k,e.role
    t=obs['step']
    key,model,nets,book=extra
    def finish(b,a=None):
        if b!=a:
            r.decisions+=1
            e.response.reset_motion()
            e.exchange.clear()
        return r.sent(b)
    def keep():
        r.life=0
        return r.sent(old(e,obs))
    if m>=60:
        from free19 import select
        return select(e,obs,old,m,extra,r,z)
    if m<50:
        if r.n<9 or r.error()<.152:return keep()
        p=r.estimate(model)
        threshold=(.57,.45,.65,.53,.45,.39,.48,.45,.53,.5)[m-40]
        if p>=threshold+.1*(r.n<22) and r.error()>.215:r.start19=True
        if not getattr(r,'start19',False) or p<threshold-.15:return keep()
        if book is not None:
            if r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
            v=lookup(k,z,i,book,2)
            if v is None:return keep()
            b,gap,mass,num=v
            if m in (41,43,45) and num<3:return keep()
            if m==42 and (gap<.022 or mass<.85):return keep()
            if r.repeat>=2 and r.last==b and b!=4:return keep()
            return finish(b)
        if m in (40,41,42):w=nets
        elif m in (43,44,45):w=nets[:1]
        elif m==46:w=nets[1:2]
        elif m==47:w=nets[-1:]
        else:w=nets[:2]
        b=drive(k,z,i,t,r,w,temp=.45 if m in (42,45,49)else 0.)
        return finish(b)
    # Try more aggressive changes on imitation partners.
    if r.n<10 or r.error()<.14 or t>=388:return keep()
    j=(m-50)%5
    if m>=55 and (r.n<20 or r.error()<.20):return keep()
    if j==0:return finish(drive(k,z,i,t,r,nets))
    a=old(e,obs)
    if r.stall>=7 or r.freeze>=29:
        r.life=0
        return r.sent(a)
    b=drive(k,z,i,t,r,nets,(0.,1.,2.8,4.8,7.5)[j],a)
    return finish(b,a)

