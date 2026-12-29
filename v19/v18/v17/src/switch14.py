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
    weak=(r.held>=17 or r.pause>=42 or r.n>=50 and r.items<r.n*.09)
    if m in (10,12,13,16):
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

