"""Correct task decisions using the measured effect of deviating from the reference policy."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from sprout25 import logits,load
from forkact25 import choose as default
import arrange29
ROOT=Path(__file__).parent
OPTIONS={}
@lru_cache(10)
def model(name):
    return load(ROOT/('trial29_'+name+'.npz'))
def teacher(p,d):
    if len(p[0])==d and len(p[-1])==25:return p
    assert len(p[0])<=d and len(p[5]) in (19,25)
    w=list(p)
    w[0]=np.pad(w[0],((0,d-len(p[0])),(0,0)))
    if w[-1].size==19:
        choice=[*range(18),3,4,0,2,10,11,18]
        w[4]=w[4][:,choice].copy()
        w[4][:,18:24]*=.56
        w[5]=w[5][choice].copy()
        w[5][18:24]=-120
    return w
def rank(a,z,t,p,perturb,net,cutoff,slope):
    x,h=a.features(z,t)
    if not hasattr(a,'trialMacro29'):a.trialMacro29=teacher(p,len(x))
    y=logits(x,h,a.trialMacro29)
    k=int(y.argmax())
    if perturb and ((a.tail>=3 and a.tail%4==3)or (a.empty>=28 and a.empty%5==3)or(a.blocked>=7 and t%5==0)):
        v=y[k]
        y[k]-=100;alt=int(y.argmax())
        if h[alt]>-40:k=alt
        else:y[k]=v
    active=h>-40
    inputs=np.empty(len(x)+96,'f')
    inputs[:-96]=x;inputs[-96:-72]=0.;inputs[k-96]=1.8
    inputs[-72:-48]=active
    inputs[-48:-24]=np.where(active,np.maximum(-8,np.minimum(8,h))*.14,0.)
    diff=y[k]-y
    inputs[-24:]=np.where(active,np.maximum(-1.5,-.10*diff),0.)
    v=logits(inputs,0.,net)
    score=np.where(active,v-slope*np.minimum(15.,diff),-100.)
    score[k]=-100
    alt=int(score.argmax())
    return (alt if score[alt]>cutoff else k),k,inputs,h,v
def choose(a,z,t,p,perturb):
    if not isinstance(a,arrange29.Expiry) or a.m27 not in OPTIONS:
        return default(a,z,t,p,perturb)
    action=a.move(z,t)if a.pick>=0 else -1
    if action>=0:return action
    tag,cutoff,slope=OPTIONS[a.m27]
    a.pick=rank(a,z,t,p,perturb,model(tag),cutoff,slope)[0];a.tick=t
    action=a.move(z,t)
    return action if action>=0 else 4

