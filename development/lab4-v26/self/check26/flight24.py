"""Reconcile cloned controllers with independent, from-scratch collaborators."""
import numpy as np
import identify24, sense24, pilot24, tray24

def profile(e,s,r):
    t=r.t
    if t<10:return (0.,)*6
    if not hasattr(r,'skill')or t<34 or t%5==2:
        x=identify24.features(t,r.fit.n,r.fit.cum,s.loss,s.prob,s.features(e.k))
        r.skill=sense24.inference(e.profile24,x)
    return r.skill

def switch(e,m,s,r):
    g=pilot24.recommend(e,e.k,m,e.model24)
    t=r.t
    if t<14:return -1
    p=profile(e,s,r)
    v=min(s.loss)
    if v<3 or v<=.085*t or p[0]>.49 or sum(s.prob[:3])>.52:return -1
    if p[5]>=.64 or p[5]+p[4]>.84 and p[5]>.49:
        if t<17:return -1
        return 10 if 10 in e.books24 else -1
    if g==6 and p[5]>.32:return -1
    if g in (3,4,5):
        if p[5]+p[4]>.57 or sum(p[1:4])<.30:return -1
        if m==1 and g in (4,5)or m==6 or m==7 and g in (3,5):
            return 9
    return g

def fly(e,obs,old,m):
    s=e.sense24;r=e.track24
    g=switch(e,m,s,r)
    if g!=10 and s.previous[5] and any(v==9 for c,v in s.previous[5]):
        a=tray24.choose(e,obs)
        if a is not None:return a
    if g==10:
        # Use the conservative guard conditions for raw policy-gradient partners.
        return pilot24.react(e,obs,old,e.raw24,6,m)
    return pilot24.react(e,obs,old,e.books24,g,m)

