"""Allow an alternate service model only after non-scripted interactions on the divider."""
from functools import lru_cache
from pathlib import Path
from track25 import Track,override
from dynamics import encode
from arrival25 import Arrival,bank
from exchange27 import Carry,Relay
from forkact25 import choose
from sprout25 import load
ROOT=Path(__file__).parent
CONFIG={2:('silk',288,0)}
@lru_cache(8)
def model(name,epoch):
    return load(ROOT/'act'/name/('net%d.npz'%epoch))

class Divider:
    def __init__(self,e,z):
        self.a=(Carry if e.surface24==2 else Relay)(e.k,z,e.role)
        self.w=Track()
        self.guess=Arrival()
        self.policy=None
        self.stop=False
    def willing(self,e,z,t,v):
        w=self.w
        if w.strong(7)or min(w.bad)<max(.134*t,3):return False
        m=e.surface24
        rule,bc,warm,pg,cold=self.guess.vote(e.k,z,e.role,t,m,bank(e.root24/'fit25_arrival10.npz'))
        if v>=10:
            if t!=25:return False
            f=w.stats[1];drops=sum(f[2:8]);good=w.fed if self.a.side else w.stats[0][2]
            if v in (10,11,14) and not self.a.side:return False
            if v in (13,15) and self.a.side:return False
            if good<(3 if v==11 else 5 if v==14 else 4) or drops-good>(2 if v==11 else 1 if v in (10,15,12) else 0):return False
            if v!=11 and (rule>.35 or bc>.5):return False
            return True
        if v==0:return True
        if v==2:return (rule<.30 and bc<.42) or (w.fed>=1 and min(w.bad)>=.33*t)
        if v==3:return rule<.20 and bc<.32 and (warm>.25 or w.fed>=2 or w.stats[1][5]>=2)
        if v==4:return rule<.175 and max(w.ll)<-.55*t and bc<.45 and w.still<15
        if v==5:return min(w.bad)>.268*t and max(w.ll)<-.78*t
        if rule>.20 or bc>.52:return False
        if self.a.side:
            if w.nochange>18 and not w.fed:return False
            if w.still>=19 or w.dry>=31:return False
            return warm>.37 and w.moved>.12*t
        if w.nochange>17:return False
        return warm>.68 and (w.stats[1][5] or w.stats[1][6]) and w.moved>.28*t

    def act(self,e,o,old,config,version):
        if self.stop:return old(e,o)
        w=self.w;a=self.a;t=o['step'];z=encode(e.k,o)
        if t:a.note(z,w.last,t)
        if self.policy is None:
            w.observe(e.k,z,e.role,t);self.guess.watch(e.k,z,e.role,t,w.last)
            if t in (25,39,56,78) and not e.active and self.willing(e,z,t,version):
                name,at,self.twist=config
                self.policy=model(name,at)
                self.first=t
            elif t>=78 or (version==0 and t>=25):self.stop=True
        if self.policy is not None:
            u=choose(a,z,t,self.policy,self.twist)
            return w.sent(e,override(e,u),18)
        w.last=int(old(e,o));return w.last

def play(e,o,old,config,version=1):
    if not hasattr(e,'crossing27'):e.crossing27=Divider(e,encode(e.k,o))
    return e.crossing27.act(e,o,old,config,version)

def trial(e,o,old,etc):
    ver=int(etc[0])
    cfg=(etc[1],int(etc[2]),int(etc[3]))if len(etc)>1 else CONFIG[e.surface24]
    return play(e,o,old,cfg,ver)
