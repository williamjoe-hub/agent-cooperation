"""Emulate only m9 gamma router, replacing the last branch with test policy."""
import sys,functools
from pathlib import Path
D=Path(__file__).resolve().parent
G=D.parent/'candidates/gamma/src'
sys.path.insert(0,str(G))
from dynamics import encode
import lane24, sense24, decide24, pilot24, identify24, specialist24, router24, routes10, coord
sys.path.insert(0,str(D/'release/agent'))
import brigade24
ALWAYS=True
@functools.lru_cache(1)
def shortcuts():
    return coord.load_library(G/'shortcuts24.npz')

def choose(e,o,old,book,bank):
    if o['step']==0 and e.plan:
        board=tuple(map(tuple,o['objects']))
        extra=shortcuts().get(board)
        if extra:e.plan=routes10.improve(e.k,encode(e.k,o),e.plan,extra)
    m=9;e.root24=G;e.surface24=m
    s,r=decide24.observe(e,o,bank)
    if e.active:return s.sent(old(e,o))
    if not hasattr(e,'books24'):
        e.books24=router24.tables(G/'response24.npz',m)
        e.expert24={g:{6:v} for g,v in e.books24.items()if g>=10}
        e.record24=specialist24.Record()
    w=e.record24;w.observe(e,m)
    z=s.previous;i=e.role
    u=None
    gate=(r.t>=21 and not w.fed and not w.held and w.stat.features()[5]>.13 and min(s.loss)>.15*r.t and 10 in e.expert24)
    mode=type(e).mode
    backup=mode and (not w.fed and not w.held and r.t>=18 and min(s.loss)>.26*r.t and s.prob[6]>.81)
    if mode==2:
        backup=backup and (w.frozen>=11 or r.same>15 or w.static>r.t*.47)
    if mode==3:
        backup=backup and (r.drought>=32 or s.clash>=3 or w.static>r.t*.47 or s.hold>32)
    if mode==4:
        backup=backup and w.frozen>=16 and s.hold>=18 and z[i+2]!=3
    if mode in (5,6):
        backup=backup and r.t>=45 and (w.since>=45 and w.static>r.t*.53)
        if mode==6:backup=backup or (not w.fed and not w.held and s.n>30 and s.prob[6]>.92 and min(s.loss)>.34*r.t and s.clash>=2)
    u=brigade24.action(e,o,gate or backup)
    if u is None:
        if gate:u=pilot24.react(e,o,old,e.expert24[10],6,m)
        else:u=lane24.choose(e,o,old,book,s.prob)
    else:decide24.commit(e,u)
    a=e.brigade24
    e.tag=[int(gate),int(backup),a.plan[1] if a.plan else -1,r.drought,a.still,a.clash,w.fed,w.held]
    return s.sent(u)
