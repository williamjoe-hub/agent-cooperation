from event16 import act
from memory16 import Evidence as Record,policy
from dynamics import encode
def follow(e,obs,code,nets,old):
    if not hasattr(e,'rec16'):e.rec16=Record()
    r=e.rec16
    z=encode(e.k,obs);k=e.k;i=e.role;t=obs['step']
    r.update(k,z,i)
    if code>=40:
        from unlock16 import explore
        a=explore(r,k,z,i,code%10==1)
        if a is not None:
            r.mode=True
            return r.sent(a)
        code={40:0,41:0,42:23,43:25,44:26,45:20,46:27,47:24,48:28,49:22}[code]
    use=(r.n>=12 and t<379 and r.error()>=.197)
    if not code:use=False
    if code>=20:
        use=r.n>=15 and r.error()>=.215 and t<379
        if code in (26,27,28,29):
            if r.n>=15 and (r.freeze>19 or r.held>17 or r.pause>=36 or r.clash>=2):r.cut=t+68
            if r.cut<t:use=False
    if code==9:use=r.n>=14 and r.error()<.135 and t<378
    if code==10:use=r.n>=15 and r.error()>=.235 and t<379
    if code in (5,6,7,8):
        if r.n>=16 and (r.freeze>=20 or r.quiet>=29 or r.held>=21 or r.pause>=46 or r.stall>=7):
            r.cut=t+(63 if code in (5,7) else 18)
        if t>=r.cut:use=False
    if r.amber>0:
        r.amber-=1
        use=False
    if (r.freeze>33 or r.quiet>=44) and r.mode:
        r.amber=15
        use=False
    if not use:
        if r.mode:
            e.response.reset_motion()
            e.exchange.clear()
            for a in ('adapt','match14'):
                if hasattr(e,a):delattr(e,a)
            r.mode=False
        r.goal=None
        return r.sent(old(e,obs))
    if code in (1,5,6,9,10):w=0.
    elif code in (2,7,8):w=1.
    elif code==3:w=.5
    else:w=.75 if r.held>=14 or r.pause>=35 or r.error()>.34 else .15
    r.mode=True
    r.decisions+=1
    if not code:use=False
    if code>=20:return r.sent(policy(r,k,z,i,t,nets,code,e))
    return r.sent(act(k,z,i,r,t,nets,w))
