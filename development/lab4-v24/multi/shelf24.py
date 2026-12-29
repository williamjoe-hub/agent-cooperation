"""Batch onions across a wall if the partner has left the pantry to us."""
from robust import journeys
from dynamics import encode
from belief20 import Belief
from detect20 import evidence

WALL=(12,21,30,39)
class Supply:
    def __init__(self):
        self.timer=0
        self.touch=0
        self.last=None
        self.cool=0
        self.focus=False
        self.inv=None
        self.missed=0
        self.near=0.
        self.room=0.
        self.far=0.
        self.lastpos=None
        self.lock=0
        self.supply=0
        self.batch=0
    def update(self,k,z,i):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        self.touch=(self.touch+1) if h==self.inv else 0
        self.inv=h
        self.near=.95*self.near+(b//4%9<=2)
        self.room=.95*self.room+(b//4%9==4)
        self.far=.95*self.far+(b//4%9>=5)
        self.lock=self.lock+1 if b//4==self.lastpos else 0
        self.lastpos=b//4
        self.supply+=int(self.last is not None and self.last[2+i]==3 and h==1 and self.last[5]!=z[5])
        self.last=z
        self.cool=max(0,self.cool-1)
    def act(self,k,z,i,r,mode,t):
        s,q,h,g,pots,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;b=q//4
        if r.n<12 or r.error()<.41 or self.cool:return
        if h not in (1,3) or min(pots)<=20 or pots[1]<=20:
            self.focus=False
            return
        left=p%9<=2
        stock=[c for c in WALL if items.get(c)==3]
        need=pots[1]-20
        if self.touch>16 or r.repeat>=4 or r.clash>=4:
            self.focus=False;self.cool=8;return
        def to(c,side=0):
            for block in ((b,-1) if self.lock>=1 else(-1,)):
                for pose,seq in journeys(k,s,block).get(c,()):
                    if side and pose//4!=side:continue
                    if (seq[0]<4 and k.moves[s][seq[0]]//4==b and self.lock>2):return
                    return seq[0]
        if not stock and not self.focus:
            if not left:return
            if need<2 or h!=3:return
            if t>354:return
            if mode>=10 and r.orders<1:return
            m=mode%10
            if m==1 and (r.loads>0 or self.room>5):return
            if m==2 and (self.near>5 or self.room>4):return
            if m==3 and r.loads>r.n*.014:return
            if m==4 and (self.room>8 or r.loads>r.n*.016):return
            if m==5 and r.error()<.56:return
            if m==6 and self.far<10:return
            if m==7 and (r.loads>0 or self.near>4 or self.room>5):return
            if m==8 and self.room>9:return
            self.focus=True
            self.batch=need
        if stock:self.focus=True
        if not self.focus:return
        if self.lock>=4 and b==31:
            self.focus=False
            return
        reserve=int(g==3 and r.loads>0 and mode%10 not in (1,3,5))
        if h==3:
            limit=need-reserve-1
            if left and len(stock)<limit and self.supply<17 and self.lock<5 or (
                    left and len(stock)<limit and self.supply<17 and b%9>=5):
                c=next((v for v in WALL if v not in items),None)
                if c:return to(c,c-1)
            if left and b in (47,48,49) and self.lock>1:return
            return to(32,31)
        if left and len(stock)<max(1,need-reserve):
            if self.lock>=3 and b==10:return
            return to(9)
        if stock:
            c=next((v for v in reversed(WALL) if v in stock),None)
            return to(c,c+1)
        self.focus=False

def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'batch24'):e.batch24=Supply();e.s24=Belief()
    r=e.s24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i);r.infer(coef)
    e.batch24.update(k,z,i)
    a=e.batch24.act(k,z,i,r,type(e).mode,o['step'])
    if a is not None:
        e.response.reset_motion();e.exchange.clear()
        return r.sent(a)
    return r.sent(old(e,o))
