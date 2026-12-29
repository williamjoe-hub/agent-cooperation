"""Condition a short-horizon service policy on a single partner's visible actions."""
from signal26 import Signal,TICKS,vector
from arrival25 import bank,predict,Arrival
from track25 import Track,override
from dynamics import encode
from sprout25 import load
from forkact25 import choose
from look26 import Partner,Room

MAIN={1:('saucer2000',1),3:('tart1600',0),4:('spinner3200',1),5:('fountain1600',1),
      6:('clover2800',0),7:('ember1500',0),9:('oak600',1)}

def decide(m,e,q,t,w,v):
    rule,bc,warm,pg,cold=map(float,q)
    if m==4:
        return t>=21 and warm>.82
    if m==9:
        room=getattr(e,'room26',None)
        if room and room.kind=='tonic':return False
        if v==1:return t>=15 and warm>.57 and pg<.27
        if v==2:return t>=21 and warm+bc>.75 and bc<.50 and rule<.2
        if v==3:return t>=21 and warm>.82
        if v==4:return t>=15 and warm>.57 and pg<.27
    if m==7:
        if getattr(getattr(e,'score25',None),'policy',None)=='harvest2850'and pg>.08:return False
        if v==1:return t>=21 and warm+bc>.75 and rule<.20 and bc<.50
        if v==2:return t>=15 and warm>.57
        if v==3:return t>=15 and warm+cold>.73 and bc<.15
        if v==4:return t>=15 and warm>.57
    return t>=15 and warm>.57

class Read:
    def __init__(self,e,z):
        self.w=Track();self.a=Arrival();self.s=Signal()
        self.actor=(Room if e.surface24==9 else Partner)(e.k,z,e.role)
        self.stop=False
        self.model=None
    def act(self,e,o,old,params,v):
        if self.stop:return old(e,o)
        k=e.k;i=e.role;t=o['step'];m=e.surface24
        w=self.w;a=self.actor
        z=encode(k,o)
        if t:a.note(z,w.last,t)
        if self.model is None:
            w.observe(k,z,i,t)
            self.a.watch(k,z,i,t,w.last)
            self.s.watch(k,z,i,t,w,params('moves'),params('grid'+str(m)))
            if t in TICKS and not e.active and not w.strong(6) and min(w.bad)>=max(3,.12*t):
                prior=self.a.vote(k,z,i,t,m,bank(params('arrival10')))
                q=predict(vector(self.s,m,t,w,prior),bank(params('switch')))
                if decide(m,e,q,t,w,v):
                    name,self.shake=MAIN[m]
                    if m==7 and v in (3,4):name='arcade1600';self.shake=1
                    if m==9 and v==4:name='station2400';self.shake=1
                    self.model=load(params(name))
                    self.start=t
            if t>=82 and self.model is None:self.stop=True
        if self.model is not None and not e.active:
            act=choose(a,z,t,self.model,self.shake)
            return w.sent(e,override(e,act),14)
        w.last=int(old(e,o))
        return w.last
def play(e,o,old,params,v=1):
    if e.surface24 not in MAIN:return old(e,o)
    if not hasattr(e,'forecast26'):e.forecast26=Read(e,encode(e.k,o))
    return e.forecast26.act(e,o,old,params,v)

