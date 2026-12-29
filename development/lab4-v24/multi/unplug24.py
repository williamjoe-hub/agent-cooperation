"""Create space at the pantry door when neither cook can pass."""
from shelf24 import *
class Gap:
    def __init__(self):
        self.trouble=0
        self.request=0
        self.give=0
        self.prior=None
        self.noticed=0
        self.same=0
        self.outside=0
    def resolve(self,k,z,i,r,m):
        s,b,h,g,pots,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p,q=s//4,b//4
        self.same=1+self.same if self.prior==q else 0
        self.prior=q
        stuck=q in (47,48,49,50) and p%9>=4 and g==1 and min(pots)>20
        self.trouble=self.trouble+1 if stuck else max(0,self.trouble-2)
        if g==3 or p%9<=3 or min(pots)<=20:
            self.give=0;self.trouble=0;self.outside=0
        if r.n<15 or r.error()<.4:return
        if self.trouble>=24 and r.flat>=25 and self.give<=0:
            self.give=22;self.trouble=0;self.noticed+=1
        if self.give>0:
            self.give-=1
            if m in (1,5,8):sit=(52,51,40)[(self.noticed-1)%3]
            elif m==2:sit=24
            elif m in (3,4,6,7):sit=52
            else:sit=51
            if 5<=m<=8:
                c={5:58,6:41,7:59,8:39}[m]
                if self.give>7 and h==1 and c not in items and len(items)<3:return k.first[61][s]
                if h==5 and c not in items:
                    for pose,seq in journeys(k,s,-1).get(c,()):
                        if pose//4 in (49,40,50):return seq[0]
            if self.give>8:
                if p==sit:
                    if m==3:return (r.n%4)
                    if m in (6,7,8):return 3
                    return 4
                targets={52:61,51:60,40:41,24:23}
                return k.first[targets[sit]][s]
            if 1<=self.give<=8:
                if m==4 and p==49 and q==48:return 0
                return k.first[9][s]

def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'gap24'):
        e.gap24=Gap();e.s24=Belief()
    r=e.s24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i);r.infer(coef)
    a=e.gap24.resolve(k,z,i,r,type(e).mode)
    if a is not None:
        e.response.reset_motion();e.exchange.clear()
        return r.sent(a)
    return r.sent(old(e,o))
