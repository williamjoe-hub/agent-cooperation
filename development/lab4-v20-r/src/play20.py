"""Select a stochastic best response from the current episode's visible transitions."""
import numpy as np
from belief20 import Belief
from dynamics import encode
from flow19 import lookup
from detect20 import evidence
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
            predictor=(d['evidence'+label],d['forecast'+label]) if 'evidence'+label in d else None
            out[tuple(map(tuple,d[key]))]=(int(label),d['weights'+label],books,predictor)
    return out
def select_group(m,r,g):
    n=r.n
    if n<6:return
    err=r.error()
    strong=g==2 and r.score[2]-r.score[1]>.6
    if m==1:
        if min(r.mistake)<2 or err<.10:return
        if g==2 or err>.37:r.recover20=42
        if getattr(r,'recover20',0)>0:
            r.recover20-=1
            return 2
        return 3
    if m==7:
        if err>=.15 and n>=10 and (strong or g==2 and n>=23):return 2
    if m==4:
        a,b,c=r.prob
        if c-max(a,b)>-3. or g!=1 or err<.14 or n<10:return
        return 1
    if m==6:
        if g!=1 or err>.44 or err<(.115 if n>=27 else .14):return
        if n>=8:return 1
    if m==9:
        # Accumulate relative likelihoods of the observed effective moves.
        # Keep the same assignment through short periods of ambiguous motion.
        if min(r.mistake)<2 or n<10 or err<.108:return
        a,b,c=r.prob
        if c-max(a,b)>-.8 or (g==2 and c>-4):return
        if b-a<-1.3 or b-a<-.35 and getattr(r,'relay20',0)>0:
            r.relay20=18 if b-a<-1.3 else r.relay20-1
            return 1
        return 3

def move(e,obs,old,config):
    m,coef,books,predictor=config
    k,i=e.k,e.role
    if not hasattr(e,'match20'):e.match20=Belief()
    r=e.match20
    z=encode(k,obs)
    if predictor is not None:evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i)
    g=r.infer(coef)
    group=select_group(m,r,g)
    if group in books and obs['step']<379 and r.repeat<4 and r.stall<6 and r.freeze<20:
        b=lookup(k,z,i,books[group],1 if group==1 else 2)
        if b is not None and not(r.repeat>=2 and r.last==b and b!=4):
            e.response.reset_motion()
            e.exchange.clear()
            r.decisions+=1
            return r.sent(b)
    return r.sent(old(e,obs))
