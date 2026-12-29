from tasks18 import Journal,choose
from dynamics import encode
def act(e,obs,old,config):
    m,nets=config
    if not hasattr(e,'journal18'):e.journal18=Journal()
    k,i=e.k,e.role
    r=e.journal18
    z=encode(k,obs);t=obs['step']
    r.update(k,z,i)
    if 101<=m<=105:
        if e.config17 and e.config17[0]==42:
            target=61
            threshold=[.38,.44,.50,.40,.40][m-101]
        elif e.config17 and e.config17[0]==39:
            target=16
            threshold=[.27,.32,.35,.30,.30][m-101]
        else:
            target=5
            threshold=[.27,.33,.38,.30,.30][m-101]
        if r.n<12 or r.error()<.165:
            r.life=0
            return r.sent(old(e,obs))
        if m==104:threshold-=.12*(r.flat>26 or r.held>=24 or r.stall>=6)
        if m==105 and r.n>=33 and (r.held>=24 or r.since16>=42 or r.flat>=25):r.accept=True
        if r.error()>=threshold and (r.n>=23 or r.error()>=threshold+.085):r.accept=True
        if not getattr(r,'accept',False):return r.sent(old(e,obs))
        m=target
    if 91<=m<=99:
        from recover18 import rescue
        return rescue(e,obs,r,k,z,i,t,m,nets,old)
    if m in (60,61,62,63,64,65) and e.config17 and e.config17[0]==42:
        import play17
        old=lambda ep,o:play17.act(ep,o,type(ep).v16act)
    if m==60:return r.sent(old(e,obs))
    if m==90:return r.sent(type(e).v16act(e,obs))
    if r.n<12 or r.error()<.165:
        r.life=0
        return r.sent(old(e,obs))
    if m>=10:
        from rescue18 import route
        b=route(e,r,k,z,i,t,m,nets,old,obs)
        return r.sent(b)
    if m in (1,2,3):
        b=choose(r,k,z,i,t,nets,m,None)
        return r.sent(b)
    a=old(e,obs)
    if t>=380 or r.freeze>=26 or r.repeat>=5 or r.stall>=7:
        r.life=0
        return r.sent(a)
    b=choose(r,k,z,i,t,nets,m,a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)
