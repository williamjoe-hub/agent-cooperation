"""Choose a work style once, from the observed prefix of just this episode."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from dynamics import encode
from light30 import Pilot,weights
from vendor30 import predict

@lru_cache(4)
def load(name):
    with np.load(Path(__file__).with_name('assign30_'+name+'.npz'),allow_pickle=False)as f:
        return {k:f[k]for k in f.files}

def fields(x):
    u=np.concatenate([x[:640],x[1408:1632]])
    return np.rint(np.clip(u,-3.96,3.96)*32.).astype('i1')
def choose(x,net,caution,cut):
    feats=fields(x)[None,net['ix']].astype('f')*(1./32.)
    v=predict(feats,net)[:,0]
    d=v-v[:,:1]
    score=d.mean(0)-caution*d.std(0)
    j=int(score.argmax())
    return j if score[j]>cut else 0
@lru_cache(36)
def specialize(key,style):
    A,a,B,b,C,c=weights(key)
    signal=np.zeros(32,'f')
    if style:signal[style-1:30:5]=1.375
    matrix=A.copy()
    matrix[1632:]=0.
    return matrix,a+signal@A[1632:],B,b,C,c
def cast(actor,config):
    name,gate,caution,margin=config
    if gate[:4]=='role':j=int(gate[4:])
    else:j=choose(actor.features2()[0],load(gate),caution,margin)
    return specialize(name,j),j

class Orchestra:
    def __init__(self):
        self.history=[]
        self.driver=None
        self.closed=False
        self.last=4
        self.handover=None
    def act(self,e,o,old,config):
        if self.closed:return old(e,o)
        low,high,detail=config
        t=o['step'];z=encode(e.k,o)
        if self.driver is None:
            self.history.append((z,self.last))
            self.last=int(old(e,o))
            if t>=high+1:
                self.closed=True;self.history.clear()
                return self.last
            if e.active or t<low:return self.last
            c=getattr(e,'forecast26',None)
            if c is None or not c.promoted:return self.last
            self.driver=Pilot(e.k,e.role)
            for step,(frame,u) in enumerate(self.history):
                self.driver.last=u
                self.driver.observe(frame,step)
            self.model,take=cast(self.driver,detail)
            self.handover=t,take
            self.history.clear()
        else:
            self.driver.last=self.last
            self.driver.observe(z,t)
        self.last=int(self.driver.macro(self.model,1))
        return self.last
def play(e,o,old,config):
    if not hasattr(e,'assignment30'):e.assignment30=Orchestra()
    return e.assignment30.act(e,o,old,config)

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
            trip.policy,trip.preference=cast(a,(cfg[0],*cfg[3:]))
        else:
            if t>=108:trip.closed=True
            trip.last=trip.w.last=int(old(e,o))
            return trip.last
    trip.last=a.macro(trip.policy,cfg[1])
    return trip.last
