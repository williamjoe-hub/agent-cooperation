def decide(e,r,prob):
    t=e.room_like24
    n=t.n
    if n<4 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:
        return
    a,b,d=t.cum[3:]
    best=max(a,b,d)
    if best-max(t.cum[:3])<2.4:
        return
    if n<15 and (best/n<-1.12 or r.error()>.52):
        return
    if n>=15 and (best/n<-1.18 or r.error()>.47):
        return
    if prob is not None and n>16 and prob[6]>.80:
        return
    if d>max(a,b):
        return 'direct'
    return 'near' if b>a else 'pose'

def choose(e,obs,old,book,prob=None):
    if e.active or e.config22 is None or e.config22[0]!=9:
        return old(e,obs)
    k=e.k
    i=e.role
    z=encode(k,obs)
    if not hasattr(e,'room_r24'):
        e.room_r24=Belief()
        e.room_like24=Est()
        e.room_batch24=Supply()
        e.room_gap24=Gap()
        e.room_previous24=None
        e.room_trace24={}
    r=e.room_r24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    if r.n<90 or (r.n<260 and r.n%3==1):
        e.room_like24.obs(k,r.old,z,i,r.last,obs['step'])
    r.update(k,z,i)
    r.infer(coef)
    if z[2:]!=e.room_previous24:
        e.room_previous24=z[2:]
        e.room_trace24.clear()
    n=e.room_trace24.get(z,0)
    e.room_trace24[z]=n+1
    e.room_batch24.update(k,z,i)
    u=e.room_gap24.resolve(k,z,i,r)
    pg=(prob is not None and prob[6]>.55) or r.error()>.51
    if u is None and pg:
        u=e.room_batch24.act(k,z,i,r,obs['step'])
    label=decide(e,r,prob)
    if u is None and label is not None and n<3:
        value=key(k,z,i,label=='pose')
        if value is not None and value<1<<57 and 0<obs['remaining']<=94:
            u=lookup(book.get(label+'_finish'),value|(obs['remaining']<<57))
        if u is None:
            u=lookup(book.get(label),value)
    if u is not None:
        e.response.reset_motion()
        e.exchange.clear()
        return r.sent(u)
    return r.sent(old(e,obs))
