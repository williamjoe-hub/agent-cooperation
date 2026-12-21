"""Controller selection from within-episode motion and work observations."""
from dynamics import encode,step
from cross import predict
from chef14 import History,features
import numpy as np
class Match(History):
    def __init__(self):
        super().__init__()
        self.n=self.quiet=self.hold=self.pause=self.decisions=self.amber=0
        self.mistake=[0]*3
        self.items=self.bowls=self.tasks=0
        self.spent=0
        self.mode=False
    def update(self,k,z,i):
        prev=self.old
        self.see(z,i)
        if prev is None:return
        self.n+=1
        j=1-i
        for a in range(3):
            u=predict(k,prev,j,a)
            v=step(k,prev,*((u,self.last)if i else(self.last,u)))[0]
            self.mistake[a]+=int(v[j]!=z[j] or v[j+2]!=z[j+2])
        self.quiet=self.quiet+1 if prev[4]==z[4] else 0
        self.items+=int(self.held==0)
        b,c=prev[2+j],z[2+j]
        self.bowls+=int((b,c)==(5,9))
        done=(b,c) in ((5,9),(9,1))or (b,c)==(3,1) and prev[5]==z[5]
        self.tasks+=int(done)
        self.pause=0 if done else self.pause+1
    def error(self):return min(self.mistake)/max(self.n,1)
def actor(x,net):
    w,b,v,d,c,f=net
    return (np.maximum(np.maximum(x@w+b,0)@v+d,0)@c+f)[:6]
def select(r,k,z,i,t,actors,m):
    err=r.error()
    if r.n<15 or err<.159:return
    if t>=376:return
    if m>=40:
        if err<.24:return
        if not r.hold:
            rare=(r.freeze>=22 and (r.stall>=5 or r.repeat>2)) or r.quiet>=35
            if m==40 and not rare:return
            if m==41 and not (r.quiet>=44 or r.freeze>34):return
            if m==42 and not (r.held>=28 and r.freeze>=14 or rare):return
            if m==43 and not (r.repeat>=3 and r.freeze>=17 or r.quiet>27 or r.stall>=14):return
            r.hold=15 if m in (40,43) else 27
        r.hold-=1
        m=2
    if 30<=m<40:
        import station14
        if err<.21:return
        if m in (32,33,34):
            if not r.hold:
                if m==32 and not (r.freeze>=15 or r.quiet>=20):return
                if m==33 and not (r.repeat>=3 and r.freeze>8 or r.freeze>=24 or r.quiet>=29):return
                if m==34 and not (r.repeat>=2 or r.pause>=32 or r.held>=13):return
                r.hold=19 if m==34 else 10
            r.hold-=1
        if m==35 and (r.held<10 and r.pause<28 and r.freeze<11 and r.items>.105*r.n):return
        out=station14.score(k,z,i,r,t,actors[0])
        if m!=30 and r.repeat>=2 and not (z[i+2]==5 and 0<min(z[4])<20):out[r.last]-=min(9,r.repeat*1.9)
        return int(out.argmax())
    if m>=20:
        if not r.hold:
            if m==20:active=r.repeat>=2 and r.freeze>=9 or r.quiet>=20 or r.freeze>=20
            elif m==21:active=r.repeat>=3 or r.freeze>=16 and r.held>10 or r.quiet>=23
            elif m==22:active=r.pause>48 or r.held>20 or r.quiet>=18
            else:active=r.repeat>=2 or r.freeze>13 or r.quiet>=15
            if not active:return
            r.hold=10 if m<=21 else 24
        r.hold-=1
    if m==1 and err<.23:return
    if m in (2,3,4,5,6,7,8,9) and err<.195:return
    if m in (6,7) and r.idle>=13 and r.freeze>=11:return
    if m in (8,9) and (r.n<32 or r.bowls==0 and r.pause>=39):return
    weak=(r.held>=17 or r.pause>=42 or r.n>=50 and r.items<r.n*.09)
    if m in (0,1,2,6,8) or m>=20:weight=0
    elif m in (3,7):weight=1
    elif m==4:weight=.5
    elif m==5:weight=1 if weak else .35
    else:weight=.8 if weak else 0.
    if 10<=m<=19:
        if err<.212:return
        if r.amber>0:
            r.amber-=1
            return
        if r.freeze>=(26 if m in (10,13,16) else 19) or r.quiet>=32:
            if r.mode:r.amber=21
            return
        if m in (10,11,12):weight=1 if weak else .35
        if m in (13,14,15):weight=.5
        if m in (16,17,18):weight=1
        if m in (12,15,18) and (r.held>=18 or r.idle>12):return
        if m==19:weight=0 if weak else .8
    x,bias=features(k,z,i,r,t)
    if weight==0:out=bias+actor(x,actors[0])
    elif weight==1:out=bias+actor(x,actors[1])
    else:out=bias+(1-weight)*actor(x,actors[0])+weight*actor(x,actors[1])
    if r.repeat>=2 and m not in (1,3):
        if z[i+2]==5 and 0<min(z[4])<20 and r.freeze<23:pass
        elif int(out.argmax())==r.last:out[r.last]-=min(11,1.8*r.repeat)
    return int(out.argmax())
def hybrid(e,obs,m,nets,old):
    if not hasattr(e,'match14'):e.match14=Match()
    r=e.match14
    k,i=e.k,e.role
    z=encode(k,obs)
    r.update(k,z,i)
    move=select(r,k,z,i,obs['step'],nets,m)
    if move is None:
        if r.mode:
            e.response.reset_motion()
            e.exchange.clear()
            r.mode=False
        return r.sent(old(e,obs))
    r.mode=True
    r.decisions+=1
    return r.sent(move)

