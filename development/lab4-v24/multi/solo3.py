from solo24 import *
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'solo24'):
        e.solo24=Belief();e.solo24.still=0
    r=e.solo24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.still=r.still+1 if r.old is not None and z[1-i]//4==r.old[1-i]//4 else 0
    r.walk=r.walk+1 if r.old is not None and r.old[2+i]==z[2+i] else 0
    r.update(k,z,i);r.infer(coef)
    mode=type(e).mode
    grade=mode//10;h=mode%10
    use=(r.n>=12 and r.error()>.42)
    if grade==1:use&=r.n>=24 and r.loads<r.n*.007
    if grade==2:use&=r.n>=22 and r.error()>.57
    if grade==3:use&=r.n>=22 and r.loads<r.n*.014
    if grade==4:use&=r.n>=20 and r.error()>.47 and r.clan==2
    if grade==5:use&=r.n>=20 and r.error()>.52 and r.pause>30
    if h==4 and (min(z[4])<=20 or z[i+2] not in (1,3)):use=False
    if r.walk>=17 or r.still>=5 and z[1-i]//4 in (10,16,31,47,48,49):use=False
    if use:
        a=choose24(e,o,z,r,h)
        if a is not None:
            e.response.reset_motion();e.exchange.clear()
            return r.sent(a)
    return r.sent(old(e,o))
