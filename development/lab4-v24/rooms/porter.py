"""Protected learned branches with explicit directional navigation evidence."""
import parcel
from relay import assess
import flight24
from culinary import key
import lane24

def label(e,mode):
    if not hasattr(e,'room_r24'):return
    r=e.room_r24;s=e.sense24;t=e.track24
    est=e.room_like24
    n=est.n
    if n<4 or r.stall>=6 or r.repeat>=5 or r.freeze>=25:return
    p,q,d=est.cum[3:]
    top=max(p,q,d);base=max(est.cum[:3])
    x,y,z=s.lp;cnt=min(s.loss)
    if cnt<=max(1,.095*s.n) and base>=top-2.35:
        if y>=max(x,z)+1.25 and s.n>5:return 'bring'
        return 'cool'
    if top<base+1.2 or cnt<2 or top/n<-1.22:return
    if n<15 and top/n<-1.05:return
    if mode<4:
        if assess(e)>=1:return
    elif assess(e)>=2:return
    if n>8:
        a=flight24.profile(e,s,t)
        if mode%4==1:
            if a[3]>.55 and d>max(p,q)-5:return 'direct'
            if a[1]>.6 and q>max(p,d)-4:return 'distance'
        if mode%4==2:
            if d+1.0>max(p,q):return 'direct'
            if a[3]>.5 and d>max(p,q)-4:return 'direct'
        if mode%4==3:
            u=max(range(1,4),key=lambda j:a[j])
            if a[u]>.42:return ('','distance','pose','direct')[u]
    if q+min(1.7,23/n)>=max(d,p):return 'distance'
    if d>p:return 'direct'
    return 'pose'

def respond(e,o,old,prior,prob,normal,book,mode):
    baseline=normal(e,o,old,prior,prob)
    chosen=label(e,mode)
    if chosen not in book:return baseline
    code=key(e.k,e.sense24.previous,e.role,'rule' if chosen in ('bring','cool')else chosen)
    if code is None:return baseline
    action=None
    if code<1<<56 and 0<o['remaining']<=126:
        action=lane24.lookup(book.get(chosen+'_finish'),code|(o['remaining']<<56))
    if action is None:action=lane24.lookup(book[chosen],code)
    if action is None:return baseline
    e.response.reset_motion();e.exchange.clear()
    e.room_r24.last=action
    e.mark24=chosen
    return action
