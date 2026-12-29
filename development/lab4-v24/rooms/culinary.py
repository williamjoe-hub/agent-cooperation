"""Online table selector from action evidence on the public multiroom board."""
from functools import lru_cache
from pathlib import Path
from dynamics import encode
import sense24,lane24

D=Path(__file__).resolve().parent
FILES={1:'del',2:'chill',3:'reg',4:'prox',5:'pose',6:'mot',7:'mix',8:'alt',9:'combo',10:'full',11:'direct',12:'proj'}
USEFUL=(12,21,30,39,14,23,41)
def key(k,z,i,kind):
    s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if len(it)>4 or kind!='rule' and any(v==9 for c,v in it):return
    normal,free,front=lane24.pose_map(k)
    c=front[s]
    if c in k.counters:
        present=any(x==c for x,v in it)
        keep=c in USEFUL and (h!=1 or g!=1)
        if h==1:keep|=present
        elif not present and len(it)<4:
            if h==3:keep|=max(ps)<=20
            if h==5:keep|=min(ps)>20 or g==5
    else:
        keep=(h==1 and c in (9,61)) or (h==9 and c==17)or(h in (3,5) and c in (6,32) and(h==5 or ps[int(c==32)]>20))
    if not keep:s=free[s]
    if kind=='pose':b=normal[b]
    w=0
    for t,v in reversed(it):
        w=(w<<8)|t|(128 if v==5 else 64 if v==9 else 0)
    return (w<<30)|(s<<22)|(b<<14)|(min(3,h>>1)<<12)|(min(3,g>>1)<<10)|(ps[0]<<5)|ps[1]

@lru_cache(3)
def load(file):
    return lane24.load(D/(file+'.npz'))

def select(e,z,o,s,book,mode):
    if not hasattr(e,'room_r24'):return
    r=e.room_r24
    if r.n<3 or r.repeat>=4 or r.freeze>=21 or r.stall>=4:return
    est=e.room_like24;n=est.n
    first,second,direct=est.cum[3:]
    rank=max(first,second,direct)
    pri=max(est.cum[:3])
    if n<4:return
    style='rule'
    if mode>=100 and mode<200:
        style='pose'if 'pose'in book else 'distance' if 'distance'in book else 'direct'
    elif mode>=200 and mode<300:
        style='rule'
    elif min(s.loss)<=max(1,.104*s.n) and (pri>=rank-2 or sum(s.prob[:3])>.52):
        style='rule'
    elif lane24.decide(e,r,s.prob) is not None:
        style='direct' if direct>max(first,second) else 'distance' if second>first else 'pose'
    else:return
    tag=style
    if style=='rule':
        if 'rule' not in book:
            tag='bring' if s.lp[1]>=max(s.lp[0],s.lp[2]) else 'cool'
    if tag not in book:return
    code=key(e.k,z,e.role,style)
    u=None
    if code is not None and code<1<<56 and 0<o['remaining']<=120:
        u=lane24.lookup(book.get(tag+'_finish'),code|(o['remaining']<<56))
    if u is None:u=lane24.lookup(book[tag],code)
    if u is not None:e.tag=tag
    return u

def choose(e,o,old,base,bank):
    i=e.role;k=e.k;z=encode(k,o)
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
    s=e.sense24;s.update(k,z,i)
    e.tag=None
    v=lane24.choose(e,o,old,base,s.prob)
    mode=type(e).mode
    book=load(FILES[mode%100])
    u=select(e,z,o,s,book,mode)
    if u is not None:
        e.response.reset_motion();e.exchange.clear()
        e.room_r24.last=u
        return s.sent(u)
    return s.sent(v)
