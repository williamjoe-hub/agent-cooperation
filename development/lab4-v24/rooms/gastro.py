"""Match a teammate's approach to targets. This local candidate never receives a teammate ID."""
from functools import lru_cache
from pathlib import Path
import lane24,sense24
from dynamics import encode
from culinary import key
D=Path(__file__).resolve().parent
FILES={0:'prox',1:'prox',2:'prox',3:'prox',4:'mix',5:'alt',6:'combo',7:'reg',8:'full',9:'phalanx'}

@lru_cache(3)
def load(file):
    return lane24.load(D/(file+'.npz'))

@lru_cache(1)
def model():
    import likelihood24
    bank=likelihood24.load(D/'fresh.npz')
    return tuple(tuple(a)+tuple(b) for a,b in zip(likelihood24.net(),bank))

def route(e,s,mode):
    if not hasattr(e,'room_r24'):return
    r=e.room_r24
    est=e.room_like24;n=est.n
    if n<4 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:return
    a,b,d=est.cum[3:]
    best=max(a,b,d); prior=max(est.cum[:3])
    x,y,z=s.lp
    if min(s.loss)<=max(1,.095*s.n) and prior>=best-2.2:
        if y>=max(x,z)+1.4 and s.n>5:return 'bring'
        return
    if b/n<-.99 or b<prior+1.4 or min(s.loss)<2:return
    if n<16 and (b/n<-.88 or r.error()>.52):return
    if n>22 and b/n<-.84 and s.prob[6]>.95:return
    if mode in (0,1,4):
        if b+min(1.4,22/n)>=max(a,d):return 'distance'
    else:
        if b+min(3.1,44/n)>=max(a,d):return 'distance'

def select(e,z,o,s,book,mode):
    label=route(e,s,mode)
    if label is None or label not in book:return
    code=key(e.k,z,e.role,'rule' if label in ('bring','cool') else label)
    u=None
    if code is not None and code<1<<56 and 0<o['remaining']<=120:
        u=lane24.lookup(book.get(label+'_finish'),code|(o['remaining']<<56))
    if u is None:u=lane24.lookup(book[label],code)
    if u is not None:e.tag=label
    return u

def choose(e,o,old,base,bank):
    i=e.role;k=e.k;z=encode(k,o)
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
    s=e.sense24;s.update(k,z,i);e.tag=None
    v=lane24.choose(e,o,old,base,s.prob)
    mode=type(e).mode
    if mode in (1,3,5,7,9) and e.room_like24.n==0:
        e.room_like24.models=model()
    u=select(e,z,o,s,load(FILES[mode]),mode)
    if u is not None:
        e.response.reset_motion();e.exchange.clear()
        e.room_r24.last=u
        return s.sent(u)
    return s.sent(v)
