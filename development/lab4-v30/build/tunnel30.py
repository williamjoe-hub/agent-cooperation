"""Reconsider the division of labour, once, from the visible play so far."""
import numpy as np
from dynamics import encode
from helm30 import weights

def expert(shape):
    if shape==1792:
        from transit30 import Pilot
    elif shape==1408:
        from odyssey30 import Pilot
    elif shape==1088:
        from strait30 import Pilot
    elif shape==1664:
        from light30 import Pilot
    else:raise ValueError(shape)
    return Pilot

class Team:
    def __init__(self,e,config):
        self.history=[]
        self.gate,self.min,self.max,self.margin,self.candidates=config
        self.driver=None
        self.closed=False
        self.next=self.min
        self.last=4
        self.handover=None
    def select(self,e,t):
        if self.gate=='any':return 0
        if self.gate=='first':return int(e.role==0)-1
        if self.gate=='second':return int(e.role==1)-1
        from vendor30 import model,describe,predict
        x=np.asarray([(z[i],z[i^1],z[i+2],z[3-i],*z[4])for z,k in self.history for i in [e.role]],np.int32)
        value=predict(describe(x[None],t,np.array([e.role]),e.k.w),model(self.gate))[:,0]
        score=value.mean(0)-.58*value.std(0)
        j=int(np.argmax(score))
        return j if score[j]>self.margin and self.candidates[j] else -1
    def call(self,e,o,old):
        if self.closed:return old(e,o)
        z=encode(e.k,o);t=o['step']
        if self.driver is None:
            self.history.append((z,self.last))
            self.last=int(old(e,o))
            if e.active or t<self.next:return self.last
            if t>self.max:
                self.closed=True;self.history.clear()
                return self.last
            c=getattr(e,'forecast26',None)
            if c is None or not c.promoted:return self.last
            take=self.select(e,t)
            if take<0:
                self.next=t+24
                return self.last
            self.model=weights(self.candidates[take])
            self.driver=expert(len(self.model[0]))(e.k,e.role)
            for step,(frame,u) in enumerate(self.history):
                self.driver.last=u
                self.driver.observe(frame,step)
            self.handover=t,take
            self.history.clear()
        else:
            self.driver.last=self.last
            self.driver.observe(z,t)
        self.last=int(self.driver.macro(self.model,1))
        return self.last

def play(e,o,old,options):
    if not hasattr(e,'duoRelay30'):e.duoRelay30=Team(e,options)
    return e.duoRelay30.call(e,o,old)

