"""Prepare a plate on the service side when a partner is trapped in the pantry doorway."""
from shelf24 import *
class Route:
    def __init__(self):
        self.trouble=0
        self.state=0
        self.age=0
        self.used=0
    def step(self,k,z,i,r,m):
        s,q,h,g,pots,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p,b=s//4,q//4
        if not self.state:
            stuck=(h==1 and g==1 and p%9>=4 and b in (47,48,49,50) and min(pots)>20)
            self.trouble=self.trouble+1 if stuck else max(0,self.trouble-2)
            if self.trouble<(14 if m in (1,2,5,6,8) else 52) or r.flat<16 or r.error()<.40:return
            if len(items)>2 or r.n>330:return
            self.state=1;self.age=0;self.trouble=0
        if self.age>32 or p%9<=3 or min(pots)<=20:
            self.state=0;return
        self.age+=1
        if self.state==1:
            if h==1:return k.first[61][s]
            if h!=5:self.state=0;return
            self.state=2;self.age=0
        if self.state==2:
            if self.age<11 and b in (47,48,49,50,46,37,38):return 4
            self.state=3
        if self.state==3:
            if h==5:
                pool=(58,41,39,59) if m in (1,3,5,7) else (59,58,41,39) if m in (2,4) else (41,39,58,59)
                c=next((v for v in pool if v not in items),None)
                if c is None:self.state=0;return
                for pose,seq in journeys(k,s,-1).get(c,()):
                    if pose//4 in (49,40,50):return seq[0]
            self.state=0
            return k.first[9][s]
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'gap24'):
        e.gap24=Route();e.s24=Belief();e.batch24=Supply()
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
