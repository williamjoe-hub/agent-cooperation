"""Conditional task scores based only on the current episode."""
from wake30 import Pilot as Observer,gap,paths,weights,encode
import numpy as np

_M=np.array([[-1,1,-1,-1,1,1,1,-1,1,1,0,0,0],
             [0,0,1,-1,1,-1,0,0,0,0,0,0,0],
             [0,0,0,0,0,0,0,1,1,1,1,1,-.26],
             [-.33,-.33,0,0,0,0,-.33,0,0,0,.4,.4,1]],'f')
def forecast(y):
    a=y[144:157];b=y[164:177]
    p=np.exp(.90*(a-a.max()));q=np.exp(.90*(b-b.max()))
    return _M@(p*(.725/p.sum())+q*(.415/q.sum()))

import almanac30
class Pilot(Observer):
    def __init__(self,k,i):
        super().__init__(k,i)
        self.notebook=almanac30.Memory()
    def observe(self,z,t):
        super().observe(z,t)
        self.notebook.read(self)
    def features2(self):
        x,h,d,r,p=super().features2()
        return np.concatenate((x,self.notebook.context)),h,d,r,p

    def macro(self,params,mix=1):
        k=self.k;s,q=self.p
        if self.option>=0 and gap(k.w,s//4,q//4)>4:
            if self.option==13:return 4
            if self.option==14:return self.aside()
            return self.steer(self.goal,paths(k,s),paths(k,s,q//4))
        x,h,cells,r,parts=self.features2()
        A,a,B,b,C,c=params
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        if self.option<0:
            y[:16]+=forecast(y)@y[192:].reshape(4,16)
            logits=h+y[:16]+.22*(r@y[32:96])
            best=int(logits.argmax())
            if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
                logits[best]=-100.
                alt=int(logits.argmax())
                if h[alt]>-40:best=alt
            self.option=best;self.goal=cells[best];self.began=self.t
        choices=self.priorities(self.option,self.goal,parts)
        if isinstance(choices,int):return choices
        return int((choices[:5]+y[96:101]+.29*(x[896:1056].reshape(5,32)@y[102:134])).argmax())




def apply_trip(e,o,old,m,cfg):
    if not hasattr(e,'journey29'):
        from profile29 import Switch
        e.journey29=Switch(e,encode(e.k,o),(cfg[0],1,cfg[2]))
        e.journey29.actor=Pilot(e.k,e.role)
    trip=e.journey29
    if trip.closed:return old(e,o)
    z=encode(e.k,o);t=int(o['step']);a=trip.actor
    a.last=trip.last;a.observe(z,t)
    if trip.at<0:
        trip.w.observe(e.k,z,e.role,t)
        trip.p.watch(e.k,z,e.role,t,trip.w,e.root24/'coast26_moves.npz')
        if not e.active and t in (9,11,14,21,29,41,53,68,86,108) and trip.willing(e.k,e.role,z,t,m,e.root24):
            trip.at=t
            trip.policy=weights(cfg[0])
        else:
            if t>=108:trip.closed=True
            trip.last=trip.w.last=int(old(e,o))
            return trip.last
    trip.last=a.macro(trip.policy,cfg[1])
    return trip.last

