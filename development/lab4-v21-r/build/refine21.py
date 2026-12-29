"""Episode-local selection between stochastic paths and the incumbent controller."""
from dynamics import encode
from flow19 import lookup
from belief20 import Belief
from detect20 import evidence
from functools import lru_cache
import numpy as np
@lru_cache(1)
def load(path):
    tables={}
    with np.load(path,allow_pickle=False)as d:
        for n in d.files:
            if not n.startswith('board'):continue
            m=n[5:];books={}
            for g in (0,1,2,3):
                tag=m+'_'+str(g)
                if 'k'+tag in d:books[g]=d['k'+tag],d['u'+tag]
            tables[tuple(map(tuple,d[n]))]=(int(m),books,(d['keys'+m],d['prob'+m]),d['coef'+m])
    return tables
def group(r,m,variant):
    n=r.n
    if n<5:return
    # Accumulate evidence before committing to a handoff sequence. A full
    # carry back from the middle room costs more than a short hesitation.
    a,b,c=r.prob
    err=r.error();pg=c-max(a,b);direct=b-a
    if m==1 and n>=5:
        if err<.125 or min(r.mistake)<2:return
        if r.clan==2 or pg>-.6:return
        return 3 if direct>.25 else 1
    if m==7 and n>=11 and err<.115:return 0
    if m==9:
        if n<10 or err<.105 or pg>-1.5 or direct>.25:return
        if direct<-.8 and r.sums[4]<n*.06 and min(r.mistake)>=2:r.core=36
        if getattr(r,'core',0)>0:
            r.core-=1
            return 1
        return
    if variant==50:
        if n<16 or (r.clan==2 and pg>-6) or pg>-3.2 or (m==5 and (n<26 or pg>-7.5)):return
    if variant==51 and (n<28 or pg>-6. or r.clan!=1 or err>.38 or r.items<3):return
    if m==7:
        if n>=11 and err<.115:return 0
        if pg>-.8 or r.clan==2 and pg>-2.5:return
        if err>.14 and n>8:return 3 if direct>.2 else 1
        return
    if err<.125 or min(r.mistake)<2:return
    if pg>-.6 or r.clan==2 and pg>-1.8:return
    if m==4 and n<8:return
    if m==1 and r.clan==2:return
    return 3 if direct>.25 else 1
def choose(e,obs,old,config,variant=50):
    m,books,predictor,coef=config
    k,i=e.k,e.role;z=encode(k,obs)
    if not hasattr(e,'match21'):e.match21=Belief()
    r=e.match21
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i)
    r.infer(coef)
    g=group(r,m,variant)
    if g in books and r.stall<6 and r.freeze<22 and r.repeat<4 and obs['step']<380:
        b=lookup(k,z,i,books[g],1 if g==1 else 2)
        if b is not None and not (r.repeat>=2 and r.last==b and b!=4):
            r.decisions+=1
            e.response.reset_motion()
            e.exchange.clear()
            return r.sent(b)
    return r.sent(old(e,obs))
