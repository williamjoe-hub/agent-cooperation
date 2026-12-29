from market import assess,respond as cook
from roundabout import Guard

def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):
        e.ward24=Guard();e.ward24.trust=0
    g=e.ward24;s=e.sense24;t=e.track24.t
    g.watch(e.k,s.previous,e.role,s.last)
    cohort=mode//100
    pg,scratch=assess(e)
    floor=(16,10,13,20,16,16,16,12,14,16)[cohort]
    activate=pg>=2 and t>=floor and not scratch
    if activate:g.trust=26
    else:g.trust=max(0,g.trust-1)
    if cohort in(4,5,7,8) and g.trust and not scratch:activate=True
    if cohort in(6,8) and t>=floor and pg==1 and not scratch:activate=True
    u=old(e,o,gate)
    if activate and not gate:
        a=g.plan(e.k,s.previous,e.role,o['remaining'],mode%100)
        if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'solo'
    return u

def respond(e,o,old,prior,prob,normal,book,mode):
    t=e.track24.t
    if mode//100 in(5,6,7,8,9) and t<16:return normal(e,o,old,prior,prob)
    return cook(e,o,old,prior,prob,normal,book,290)

