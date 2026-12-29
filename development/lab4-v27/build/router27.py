"""A broader mixture of policy-gradient teammates. Reset the belief and the route on each round."""
from pathlib import Path
from dynamics import encode
from arrival25 import bank,predict
from signal26 import TICKS,vector
from track25 import override
from forkact25 import choose
from sprout25 import load
from swift26 import MAIN,Read,decide
from pace27 import Flow,Studio
from functools import lru_cache

ROOT=Path(__file__).parent
POLICIES={1:('cable',2700,0),3:('citrus',2025,0),4:('angle',3375,0),5:('wok',3150,0),6:('river',2700,0),7:('solace',2925,0),9:('logan',3600,1)}

@lru_cache(12)
def model(m):
    name,epoch,_=POLICIES[m]
    return load(ROOT/'act'/name/('net%d.npz'%epoch))

def eligible(m,t,f,s,bad,strong,version):
    if t<21:return False
    if version==0:return True
    if strong or bad<max(3,.147*t):return False
    rule,bc,ppo,raw,cold=map(float,s)
    if rule>.24:return False
    if version==1:
        if m in (3,5):return True
        if m==4:return raw<.43 and cold<.48
        if m in (1,6,7):return raw<.26 and f[3]<.4
        return ppo>.47 and raw<.10 and cold<.23
    if version==2:
        if m==3:return ppo+cold>.55
        if m==5:return bc<.50
        if m==9:return ppo>.62 and f[3]<.2 and raw<.09
        if m==7:return ppo>.41 and raw<.125 and f[3]<.25
        if m==6:return ppo+cold>.66 and raw<.11 and f[3]<.29
        return ppo>.48 and raw<.11 and f[3]<.29
    return False

class Course(Read):
    def __init__(self,e,z):
        super().__init__(e,z)
        self.new=(Studio if e.surface24==9 else Flow)(e.k,z,e.role)
        self.promoted=self.closed=False
    def act27(self,e,o,old,params,version):
        if self.stop:return old(e,o)
        k=e.k;i=e.role;t=o['step'];m=e.surface24
        w=self.w;z=encode(k,o)
        if t:
            if not self.promoted:self.actor.note(z,w.last,t)
            if not self.closed:self.new.note(z,w.last,t)
        if not self.promoted and (self.model is None or not self.closed):
            w.observe(k,z,i,t)
            self.a.watch(k,z,i,t,w.last)
            self.s.watch(k,z,i,t,w,params('moves'),params('grid'+str(m)))
            if t in TICKS and not e.active:
                bad=min(w.bad);strong=w.strong(6)
                if version==0 or (not strong and bad>=max(3,.12*t)):
                    prior=self.a.vote(k,z,i,t,m,bank(params('arrival10')))
                    x=vector(self.s,m,t,w,prior)
                    q=predict(x,bank(params('switch')))
                    if not self.closed and t>=21:
                        s=predict(x,bank(ROOT/'listen27.npz'))
                        if eligible(m,t,q,s,bad,strong,version):
                            self.promoted=True
                            self.new.pick=-1
                            self.model=model(m)
                            self.shake=POLICIES[m][2]
                            self.start=t
                    if self.model is None and not strong and bad>=max(3,.12*t) and decide(m,e,q,t):
                        name,self.shake=MAIN[m]
                        self.model=load(params(name))
                        self.start=t
            if not self.promoted and t>= (21 if version==0 else 52):self.closed=True
            if t>=82 and self.model is None:self.stop=True
        if self.model is not None and not e.active:
            act=choose(self.new if self.promoted else self.actor,z,t,self.model,self.shake)
            return w.sent(e,override(e,act),17 if self.promoted else 14)
        w.last=int(old(e,o))
        return w.last

def play(e,o,old,params,version=1):
    if e.surface24 not in POLICIES:return old(e,o)
    if not hasattr(e,'forecast26'):e.forecast26=Course(e,encode(e.k,o))
    return e.forecast26.act27(e,o,old,params,version)

def trial(e,o,old,etc):
    if e.surface24 not in POLICIES:return old(e,o)
    def params(name):
        return e.root24/("coast26_moves.npz" if name=="moves"else"fit25_"+name+".npz")
    return play(e,o,type(e).core26,params,int(etc[0]))
