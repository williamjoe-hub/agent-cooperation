"""Single-episode conventions for supply and service."""
from bay26 import Bay,arrangement
from tell26 import Tell,TIMES
from sprout25 import load
from track25 import entry,override
def route(a,w,e,z,t,delta,version):
    g=(t>=64 and w.dry>=32 or w.dry>=38 or w.pause>9)
    bad=min(w.bad)
    if w.strong(5) or bad<max(3,t*.105):return False
    p=a.observer.infer(e.k,z,e.role,t,w,delta)
    a.vote=p
    if version in (11,12):return bad>=max(4,.22*t) and (p[2]>(.94 if t<30 else .84)or w.dry>=37 and p[1]<.30 and p[0]<.12)
    if version==1:return p[2]>(.89 if t<32 else .73)or g and p[0]<.14 and p[1]<.52
    if version==2:return p[2]>(.982 if t<32 else .92 if t<52 else .76)or g and p[0]<.12 and p[1]<.35
    if version==3:return p[2]>(.85 if t<28 else .69)or g and p[0]<.15
    return False
def choose(e,o,old,weights,version=2):
    k=e.k
    if not k.bridge or arrangement(k) is None:return old(e,o)
    w,z=entry(e,o);t=o['step']
    if not hasattr(e,'bay26'):
        e.bay26=Bay(k,z,e.role)
        e.bay26.observer=Tell()
    a=e.bay26
    if t:a.note(z,w.last,t)
    if not hasattr(a,'policy') and t<=TIMES[-1]:
        a.observer.update(k,z,e.role,t,w)
        if not e.active and t in TIMES and route(a,w,e,z,t,weights('tell'),version):
            a.policy=load(weights('stock' if a.side else 'dish'))
            a.when=t
            e.debug26={'first':t,'side':int(a.side),'errors':int(min(w.bad)),'p':[float(x)for x in a.vote]}
    if not e.active and hasattr(a,'policy'):
        x=a.take(z,t,a.policy)
        e.hits26=getattr(e,'hits26',0)+1
        y=w.sent(e,override(e,x),7)
        if version==12:
            from winch26 import tune
            return tune(e,o,y,2)
        return y
    a.pick=-1
    return w.sent(e,old(e,o),0)
def trial(e,o,old,version,more):
    from pathlib import Path
    root=Path(__file__).parent
    def weights(key):
        if key=='tell':return root/'tell/tell26.npz'
        name,n=more[int(key=='dish')].split('_')
        return root/'act'/name/('net'+n+'.npz')
    return choose(e,o,old,weights,version)

