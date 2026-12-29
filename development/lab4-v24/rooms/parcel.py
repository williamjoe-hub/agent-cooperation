"""Local test controller. Called only after the unchanged weak-partner guard."""
import lane24
from functools import lru_cache
from pathlib import Path
from culinary import key

@lru_cache(1)
def extra():
    import likelihood24
    fresh=likelihood24.load(Path(__file__).with_name('fresh.npz'))
    return tuple(tuple(u)+tuple(v)for u,v in zip(likelihood24.net(),fresh))

def decide(e,mode):
    if not hasattr(e,'room_r24'):return
    r=e.room_r24
    s=e.sense24
    t=e.track24
    est=e.room_like24
    n=est.n
    if n<5 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:return
    p,q,d=est.cum[3:]
    top=max(p,q,d)
    base=max(est.cum[:3])
    x,y,z=s.lp
    cnt=min(s.loss)
    if cnt<=max(1,.095*s.n) and base>=top-2.35:
        if y>=max(x,z)+1.25 and s.n>5:return 'bring'
        return 'cool'
    if top<base+1.4 or cnt<2 or top/n<-1.15:return
    if n<15 and (top/n<-.96 or r.error()>.52):return
    if n>16 and top/n<-.78 and s.prob[6]>.83:return
    if n>15 and r.error()>.47:return
    if mode in (2,3):
        import flight24
        a=flight24.profile(e,s,t)
        if n>12 and sum(a[4:])>.70:return
        if a[1]>a[2]+.52 and d<q+2:return 'distance'
    if q+min(1.7,23/n)>=max(d,p):return 'distance'
    if d>p:return 'direct'
    return 'pose'

def respond(e,o,old,prior,prob,normal,book,mode):
    baseline=normal(e,o,old,prior,prob)
    if mode in (1,3,5) and e.room_like24.n==0:
        e.room_like24.models=extra()
    label=decide(e,mode)
    if mode>=10 and mode<=14:label=('cool','bring','distance','pose','direct')[mode-10]
    if mode==4 and label not in ('bring','distance'):return baseline
    if mode==6 and label in ('cool','bring'):return baseline
    if label not in book:return baseline
    code=key(e.k,e.sense24.previous,e.role,'rule' if label in ('bring','cool') else label)
    if code is None:return baseline
    action=None
    if code<1<<56 and 0<o['remaining']<=126:
        slot=code|(o['remaining']<<56)
        action=lane24.lookup(book.get(label+'_finish'),slot)
    if action is None:action=lane24.lookup(book[label],code)
    if action is None:return baseline
    e.response.reset_motion();e.exchange.clear()
    e.room_r24.last=action
    e.mark24=label
    return action
