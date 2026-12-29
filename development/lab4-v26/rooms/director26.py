"""Assign roles using only movement, facing, pot levels, and publicly visible interactions."""
from pathlib import Path
from dynamics import encode
from sprout25 import load
from compass26 import Compass,TICKS,get,proba
from port26 import Port

class Room:
    def __init__(self,e,z):
        self.cook=Port(e.k,z,e.role)
        self.log=Compass()
        self.policy=None
        self.last=4
        self.ended=False
    def choose(self,e,z,t,weights):
        i=e.role;r=self.log;w=r.log
        bad=min(w.bad)
        if t<20 or bad<4 or bad<=.12*t+.25:return
        p=proba(get(weights/'gate26.npz'),r.features(z,i,t))
        joint,slow,raw,close,rule=p
        if joint>.24 and joint>3.*(close+rule) and (w.fetched or w.fed or joint>.70):
            return 'clove'
    def play(self,e,o,prior,weights):
        if self.ended:return prior(e,o)
        t=o['step'];i=e.role
        z=encode(e.k,o)
        a=self.cook
        if t:a.note(z,self.last,t)
        if self.policy is None:
            self.log.observe(e.k,z,i,self.last,t)
            if not e.active and t in TICKS and t<=76:
                name=self.choose(e,z,t,weights)
                if name is not None:
                    self.policy=load(weights/(name+'26.npz'))
                    e.debug25=dict(kind=name,t=t)
            if t>=76 and self.policy is None:self.ended=True
        if self.policy is None:u=prior(e,o)
        else:u=a.pick_task(z,t,self.policy)
        self.last=int(u)
        return self.last

def control(e,o,prior):
    if not hasattr(e,'room26'):
        e.room26=Room(e,encode(e.k,o))
    return e.room26.play(e,o,prior,Path(__file__).parent/'fit')

