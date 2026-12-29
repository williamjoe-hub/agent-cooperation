"""Cumulatively classify the current partner with relative predictive evidence."""
from functools import lru_cache
import numpy as np
import sense24
def features(t,n,v,loss,p,rest):
    # The two navigation models are stored as pose then distance.
    base=max(v[:3]);top=max(v[3:])
    s=max(1,n)
    return ([x/s for x in v]+[max(-2.,min(2.,(x-base)/s))for x in v[3:]]+
       [(x-top)/s for x in v[3:]]+[min(5.,(x-top)/s**.5)for x in v[3:]]+
       [max(-3.,min(3.,(top-base)/s**.5)),(top-base)/s]+[j/max(1,t)for j in loss]+list(p)+list(rest))
@lru_cache(1)
def read(path):
    with np.load(path,allow_pickle=False)as f:return tuple(f[k]for k in 'AaBbCc')
def order(r,q,k,net):
    t=r.n
    if t<6:return
    if t<=36 or t%5==2 or not hasattr(q,'dist'):
        x=features(t,q.fit.n,q.fit.cum,r.loss,r.prob,r.features(k))
        q.dist=sense24.inference(net,x)
    return q.dist

def select(s,r,k,net,strategy=0):
    p=order(s,r,k,net)
    if p is None:return -1
    t=s.n
    err=min(s.loss)/t
    p0,p1,p2,p3,p4=p
    gap=max(s.lp)/t
    if t<13:return -1
    if (err<=.064 and p0>.04 or p0>.65 or err<.1 and p0>.27):
        return 7 if t>=18 else -1
    if strategy==1:
        if p4>.56 and err>.13:return 6
        if sum(p[1:4])>.7 and p0<.22:return 2+max((1,2,3),key=p.__getitem__)
        return -1
    if strategy==2:
        if t<25 or err<.085 and t<40:return -1
        if p4>.84 and gap<-.63:return 6
        if sum(p[1:4])>.91 or t>70 and sum(p[1:4])>.82:return 2+max((1,2,3),key=p.__getitem__)
        return -1
    if max(p[1:4])>.24 and sum(p[1:4])>.74 and p0<.16:
        g=2+max((1,2,3),key=p.__getitem__)
    elif p4>.66 and err>.12:g=6
    else:g=-1
    if r.branch<0:
        if g>=0 and (t>=32 or g==6 and p4>.78 or g!=6 and sum(p[1:4])>.89):r.branch=g
        return r.branch
    if g!=r.branch:
        old=r.branch
        if p[old-2]>.15 and p[old-2]+.18>max(p[1:]):return old
        r.branch=g
    return r.branch

