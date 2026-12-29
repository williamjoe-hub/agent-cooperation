
from likelihood24 import Est

def decide(e,r,prob):
    t=e.room_like24
    n=t.n
    if n<6 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:
        return
    a,b,d=t.cum[3:]
    best=max(a,b,d)
    if best-max(t.cum[:3])<3.0:
        return
    # A confident vote for the incumbent family keeps the original schedule.
    if n>15 and (best/n<-1.25 or r.error()>.47):
        return
    if r.clan==2 and r.prob[2]>max(r.prob[:2])+1.5 and r.error()>.33:
        return
    if prob is not None and r.n>24 and prob[6]>.86:
        return
    return 'direct' if d>max(a,b) else 'pose'

def choose(e,obs,old,book,prob=None):
    if e.active or e.config22 is None or e.config22[0]!=9:
        return old(e,obs)
    k=e.k
    i=e.role
    z=encode(k,obs)
    if not hasattr(e,'room_r24'):
        e.room_r24=Belief()
        e.room_like24=Est()
    r=e.room_r24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    # Most information arrives while the partner still has several viable
    # goals. Continue sampling long enough to resolve noisy first turns.
    if r.n<100 or (r.n<260 and r.n%3==0):
        e.room_like24.obs(k,r.old,z,i,r.last,obs['step'])
    r.update(k,z,i)
    r.infer(coef)
    label=decide(e,r,prob)
    if label is not None:
        value=key(k,z,i,label=='pose')
        u=None
        if value is not None and value<1<<57 and 0<obs['remaining']<=94:
            u=lookup(book.get(label+'_finish'),value|(obs['remaining']<<57))
        if u is None:
            u=lookup(book.get(label),value)
        if u is not None and not (u==r.last and u!=4 and r.repeat>=3):
            e.response.reset_motion()
            e.exchange.clear()
            return r.sent(u)
    return r.sent(old(e,obs))

