"""Choose a complement from observed individual tendencies and recent task failures."""
import turn24,beacon24,decide24,pilot24,exit24,tray24

def kind(e,w,s,r):
    t=r.t
    p=beacon24.score(e,s,r,w)
    rule=p[0]
    bc=p[1]+p[2]+p[3]
    warm,raw=p[4:6]
    margin=w.stat.features()[-1]
    if (min(s.loss)<=.070*t and min(s.loss)<max(3,.08*t) or
        rule>.62 or rule>.29 and min(s.loss)<=.11*t):
        return 0,p
    if raw>.69 or (raw>.39 and warm+raw>.67 and margin>.036):return 2,p
    if warm>.55 or (warm+raw>.69 and warm>.2 and margin<.06):return 1,p
    return 3,p
def option(e,w,m,g,p,fallback,level):
    t=e.track24.t;s=e.sense24
    if m==0:
        if g==2:return 10
        if g==1:return 6
        if g==3:
            if p[4]>.23 or p[4]+p[5]>.55:
                return 10 if p[5]>p[4] and w.stat.features()[-1]>.04 else 6
            if min(s.loss)>.15*t and (w.since>=26 or e.track24.drought>=24):return 6
        if g==0:return -1
        if p[0]>.20:return -1
    if m==1:
        if g==2:return 10
        if g==1 and p[4]>.55:return 13
    if m==6:
        if g==2:return 10
        if g==1:return -1
    return fallback()
def act(e,obs,old,m,legacy,level=0):
    if not hasattr(e,'record24'):e.record24=legacy.Record()
    s=e.sense24;r=e.track24;w=e.record24;w.observe(e,m)
    t=r.t
    if t<14:return old(e,obs)
    typ,p=kind(e,w,s,r)
    if m==6:
        import rack24
        a=rack24.record(e,s.previous)
        if typ==1 and p[4]>.47 or typ==3 and p[4]>.26 and w.since>31 and w.frozen>16:
            v=rack24.scramble(e,s.previous,a,m,3)
            if v is None and not a.coupon:
                v=rack24.schedule.run(e,s.previous,a,obs['remaining'],1)
            if v is not None:
                a.move=v
                return decide24.commit(e,v)
        a.sequence=()
        a.move=4

    if m==0:
        if not hasattr(w,'clear'):w.clear=turn24.Access()
        a=turn24.service(e.k,s.previous,e.role,w.clear,0)
        if a is not None and (typ==1 or typ==3 and p[4]>.33 or w.clear.stand>=22):
            return decide24.commit(e,a)
    g=option(e,w,m,typ,p,lambda:legacy.route(e,m,s,r,w),level)
    w.last=g
    if g>=10:books=e.expert24[g];g=6
    else:books=e.books24
    if s.previous[5] and any(h==9 for _,h in s.previous[5]):
        if g not in books or decide24.decision(e,s.previous,g,books,obs['remaining']) is None:
            a=tray24.choose(e,obs)
            if a is not None:return a
    u=pilot24.react(e,obs,old,books,g,m)
    if m==6:e.rack24.move=u
    return u
