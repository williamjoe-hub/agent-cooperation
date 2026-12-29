"""Select a stochastic best response from the current episode's visible transitions."""
import numpy as np
from belief20 import Belief
from dynamics import encode
from flow19 import lookup
def load(path):
    out={}
    with np.load(path,allow_pickle=False)as d:
        for key in d.files:
            if not key.startswith('board'):continue
            label=key[5:]
            books={}
            for group in (1,2,3):
                name=label+'_'+str(group)
                if 'keys'+name in d:books[group]=(d['keys'+name],d['moves'+name])
            out[tuple(map(tuple,d[key]))]=(int(label),d['weights'+label],books)
    return out
from detect20 import evidence
def select_group(m,r,g,mode):
    n=r.n
    if n<6 or min(r.mistake)<2:return
    err=r.error()
    a,b,c=r.prob
    if err<.108:return
    pg=c-max(a,b)
    actor=b-a
    if m==4:
        if pg>-2 or g!=1 or err<.14:return
        if actor>1.8:return 3
        if n>=10:return 1
    if m==1:
        if pg>1.2 or g==2 and pg>-.7:
            r.recover20=38
        if getattr(r,'recover20',0)>0:
            r.recover20-=1
            return 2
        if actor>0 or n<18:return 3
    if m==7:
        if pg>2 or pg>-.6 and g==2:
            if err>.165:return 2
        if actor>1.7 and pg<-1 and mode==41:return 3
    if m==9 and mode>=42:
        if pg>-.8 or n<10 or (g==2 and c>-4):return
        if actor<-1.3 and c<-3 or actor<-.35 and getattr(r,'relay20',0)>0:
            r.relay20=18 if actor<-1.3 else r.relay20-1
            return 1
        if actor>1. or mode==42:return 3
        return
    if m==9:
        if pg>1.5 or g==2 and pg>-2:return
        if actor>(.5 if mode==40 else -.4) or r.sums[4]>.09*n or r.wait20>=28 and not r.accepted:return 3
        if n>=10 and (g==1 or a>=-1):return 1

def move(e,obs,old,config,mode):
    m,coef,books,predictor=config
    k,i=e.k,e.role
    if not hasattr(e,'match20'):
        r=e.match20=Belief()
        r.accepted=r.wait20=0
    r=e.match20
    z=encode(k,obs)
    o=r.old
    evidence(r,k,o,z,i,predictor)
    r.update(k,z,i)
    if o is not None and m==9:
        if o[3-i]==1 and z[3-i]==3 and z[5]!=o[5]:r.accepted+=1
        r.wait20=r.wait20+1 if z[5] else 0
    g=r.infer(coef)
    group=select_group(m,r,g,mode)
    if group in books and obs['step']<379 and r.repeat<4 and r.stall<6 and r.freeze<20:
        b=lookup(k,z,i,books[group],1 if group==1 else 2)
        if b is not None and not(r.repeat>=2 and r.last==b and b!=4):
            e.response.reset_motion()
            e.exchange.clear()
            r.decisions+=1
            return r.sent(b)
    return r.sent(old(e,obs))
