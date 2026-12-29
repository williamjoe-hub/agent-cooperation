"""Doorway yielding cycle. Let the other cook enter the lower junction before returning."""
from shelf24 import *
class Portal:
    def __init__(self):
        self.trouble=0
        self.request=0
        self.last=None
        self.active=False
        self.loop=0
    def step(self,k,z,i,r,mode):
        s,q,h,g,pots=z[i],z[1-i],z[2+i],z[3-i],z[4]
        p,b=s//4,q//4
        stalled=(h==1 and g==1 and p%9>=4 and b in (47,48,49,50) and min(pots)>20)
        self.trouble=self.trouble+1 if stalled else max(0,self.trouble-3)
        if p%9<4 or h!=1 or g!=1 or min(pots)<=20 or b%9<2:
            self.active=False
            self.trouble=0
            return
        if not self.active:
            if self.trouble<(13 if mode<5 else 52) or r.flat<14 or r.error()<.4:return
            self.active=True;self.loop=0
        self.loop+=1
        if self.loop>=48:
            self.active=False;self.trouble=0
            return
        if p==40 and (b==49 and s%4==1 or b in (47,50)):
            return 1
        if p==49 and b==48:
            return 0
        if p==40:
            if b==49:
                return 0
            if b==48:
                return 4
        if p==31 and b in (48,49):
            if b==48:return 1
            return 4
        if b==49 and p==50:
            return 4
        return k.first[9][s]
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'gap24'):
        e.gap24=Portal();e.s24=Belief();e.batch24=Supply()
    r=e.s24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i);r.infer(coef)
    e.batch24.update(k,z,i)
    m=type(e).mode
    a=e.gap24.step(k,z,i,r,m%10)
    if a is None and m>=10:a=e.batch24.act(k,z,i,r,8 if m<20 else 16 if m<30 else 2,o['step'])
    if a is not None:
        e.response.reset_motion();e.exchange.clear()
        return r.sent(a)
    return r.sent(old(e,o))
