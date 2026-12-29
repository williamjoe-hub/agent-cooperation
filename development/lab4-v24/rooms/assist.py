"""Compare routing conditions without changing the selected BC book."""
from life import Guard
import tureen24 as first
import flight24
def branch(e,o,g,kind):
    r=e.track24;t=r.t;s=e.sense24;w=e.record24
    if t<21:return False
    level,scratch=first.style(e)
    skills=flight24.profile(e,s,r)
    if w.stat.features()[5]>.12 or skills[5]>.24:
        g.raw=max(g.raw,24)
    g.raw=max(0,g.raw-1)
    if scratch or g.raw or not level:return False
    if level>=2 and skills[4]>.60:g.trust=32
    else:g.trust=max(0,g.trust-1)
    if not g.trust:return False
    if kind==0:return True
    good=w.fed>max(1,t/58)or w.held>=max(1,t/100)
    bad=g.reader.hand>=27 or r.drought>=38 or g.time_since_sale>=91
    verybad=g.reader.hand>=44 or r.drought>=58 or g.time_since_sale>=113
    if bad:g.fever=22
    else:g.fever=max(0,g.fever-1)
    if verybad:g.emergency=48
    else:g.emergency=max(0,g.emergency-1)
    if kind==1:return not good or g.fever
    if kind==2:return not w.fed and not w.held or g.fever
    if kind==3:return g.fever
    if kind==4:return g.emergency
    if kind==5:return t>=28 and not good and not w.fed or g.emergency
    if kind==6:return t>=26 and not good or g.emergency
    if kind==7:return t>=37 and not good or g.fever
    if kind==8:return g.emergency or (not w.fed and not w.held and t>=47)
    if kind==9:return not good and t>=24
    return False
def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'reserve24'):
        g=e.reserve24=Guard()
        g.emergency=g.raw=0
    g=e.reserve24;s=e.sense24
    g.watch(e.k,s.previous,e.role,s.last)
    u=old(e,o,gate)
    eligible=branch(e,o,g,mode//1000)
    if eligible and not gate:
        move=g.plan(e.k,s.previous,e.role,o['remaining'],mode%1000)
        if move is not None:u=move
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'solo'
    return u
def respond(e,o,old,prior,prob,normal,book,mode):
    a=normal(e,o,old,prior,prob)
    b=first.choose(e,o,a)
    if b!=a:e.mark24='adapted'
    return b
