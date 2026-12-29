"""Episode-local selection between stochastic paths and the incumbent controller."""
from dynamics import encode
from flow19 import lookup
from belief20 import Belief
from detect20 import evidence
from functools import lru_cache
import numpy as np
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
    n=r.n;a,b,c=r.prob
    err=r.error();pg=c-max(a,b);direct=b-a
    if n<5:return
    if variant>=45 and m==9:
        if n<6 or err<.09:return
        if pg>-.3 and n>12:return
        if n>=16 and r.sums[4]>n*.10:return
        if variant==45:
            if direct<-.3 and c<-1 and min(r.mistake)>=2:r.core=56
            if direct>1.25:r.core=0
            if getattr(r,'core',0)>0:
                r.core-=1
                return 1
            return
        if variant==46:
            if n<8 or pg>-.65:return
            if direct<.3 and min(r.mistake)>=2:return 1
            if direct>.85:return 3
            return
    if variant>=42 and m==9:
        if n<15 or err<.108 or pg>-2.4 or (r.clan==2 and pg>-5.):return
        if variant==42:
            if direct<-.9 and err<.32 and r.sums[4]<n*.085:return 1
        elif variant==43:
            if n<30:return
            if direct<-.25 and err<.30 and r.sums[4]<n*.063:return 1
        elif variant==44:
            if direct<-.16 and r.sums[4]<n*.11:return 1
            return 3
        return
    if variant>=42 and m==6:
        if n>=12 and err>.15 and direct>1.8 and pg<-2.5 and r.clan!=2:return 3
        return
    if m==9:
        if n<7 or err<.11 or min(r.mistake)<2 or pg>-.65:return
        if direct>.65:
            if variant==41:return 3
            return
        return 1
    if m==7:
        if n>=11 and err<.115:return 0
        if pg>-.5 and r.clan==2:return
        if err>.14 and n>8:
            return 3 if direct>.2 else 1
        return
    if m==6 and n>=10 and err<.125:return 0
    if err<.125 or min(r.mistake)<2:return
    if pg>-.6 or r.clan==2 and pg>-1.8:return
    if m==4 and n<8:return
    if m==1 and r.clan==2:return
    if variant==41 and n<12:return
    return 3 if direct>.25 else 1
def choose(e,obs,old,config,variant=40):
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
