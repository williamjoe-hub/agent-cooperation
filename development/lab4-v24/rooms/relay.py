"""Compare candidate session-local style gates using actual public observations."""
from sweep import Guard
import parcel,flight24

def assess(e):
    s=e.sense24;r=e.track24;w=e.record24;t=r.t
    if t<10:return 0
    err=min(s.loss)/t
    p=s.prob[6]
    raw=sum(flight24.profile(e,s,r)[4:])
    fit=max(r.fit.cum[3:])/max(1,r.fit.n)
    warm=w.stat.features()[0]
    strong=err>.19 and raw>.80 and (p>.73 or fit<-1.10 or warm>fit-.23)
    medium=err>.16 and raw>.60 and (p>.50 or fit<-.95 or warm>fit-.18)
    return 2 if strong or err>.45 and fit<-1.0 else 1 if medium else 0
def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):e.ward24=Guard()
    g=e.ward24;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    t=r.t;err=min(s.loss)
    pg=assess(e)
    weak=t>=16 and pg>=2
    if mode in (1,2,3,4):weak=weak and (not w.held or t>=90 and 100*w.held<t)and w.fed<max(1,t/58)
    if mode in (2,3):weak=weak and not w.fed
    if mode in (3,4):weak=weak and t>=28
    if mode in (6,7):weak=t>=13 and pg>=1
    if mode==7:weak=weak and w.fed<max(2,t/48)
    u=old(e,o,gate)
    if weak and not gate:
        a=g.plan(e.k,s.previous,e.role,o['remaining'],{8:8,9:32}.get(mode,48))
        if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'solo'
    return u

def respond(e,o,old,prior,prob,normal,book,mode):
    if assess(e) or e.track24.t<9:
        return normal(e,o,old,prior,prob)
    return parcel.respond(e,o,old,prior,prob,normal,book,0)

