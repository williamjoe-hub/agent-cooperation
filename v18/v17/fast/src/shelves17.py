"""Policy over reachable handoff cells; no coordination signal outside the observation."""
from switch14 import Match
from dynamics import encode
import numpy as np
def load(v):
    a,b,c,d,e,f=np.split(v,[12288,12352,16448,16512,18048])
    return a.reshape(192,64),b,c.reshape(64,64),d,e.reshape(64,24),f
class Watch(Match):
    def __init__(self):
        super().__init__()
        self.ready=self.prev17=0
        self.deposits=self.served=0.
    def update(self,k,z,i):
        o=self.old
        super().update(k,z,i)
        if o is None:return
        self.ready=self.ready+1 if min(z[4])==0 else 0
        self.deposits=.96*self.deposits+(o[3-i]==3 and z[3-i]==1)
        self.served=.98*self.served+(o[3-i]==5 and z[3-i]!=5)
def encode17(k,z,i,r,t):
    s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    d=k.dist;l=k.link
    lo=min(ts)
    feed=s in k.feed
    on=sum(items.get(c)==3 for c in k.bridge)
    pl=sum(items.get(c)==5 for c in k.bridge)
    need=sum(max(0,p-20) for p in ts)
    busy=sum(p<=20 for p in ts)
    mate=v if feed else h
    amount=6-need+on+(mate==3)-3*(pl+(mate==5))
    f=[feed,i]+[u==x for u in (h,v) for x in (1,3,5,9)]
    for u in ts:f.extend((u==0,u==21,u==22,u==23,u<=20,min(u,20)*.05,u<=6))
    f.extend((on/3,pl*.5,need/6,busy*.5,amount*.16,amount>=4,amount>=5,amount>=6,
             max(0,need-on-(v==3))*.25,on>=need,lo==0,t>=363,min(40,400-t)*.025))
    f.extend(min(25,x)*.04 for x in (r.freeze,r.held,r.ready,r.idle))
    f.extend((r.deposits*.3,r.served*.5))
    for y in (s,q):f.extend((y//4%k.w*.125,y//4//k.w*.125))
    f.extend(j==r.prev17 for j in range(16))
    for p in k.pots:f.extend((k.pot_cost[p]*.08,min(l[p,g]for g in k.goals)*.1,min(16,d[p].get(s,50))*.0625,min(16,d[p].get(q,50))*.0625))
    act=[4]*16;bias=[-3.5]+[-100.]*15
    def add(j,c,val,wait=False):
        if c is None or s not in d[c]:return
        u=k.first[c][s];act[j]=4 if wait and u==5 else u
        bias[j]=val
    def near(cells):
        return min((c for c in cells if s in d[c]),key=lambda c:d[c][s],default=None)
    a,b,g=map(near,(k.onions,k.plates,k.goals))
    if feed and h==1:
        add(1,a,.2 if need>on else -1)
        add(2,b,.4 if (amount>=5 or lo<=6) and not pl else -1.7)
    if h==9:add(3,g,1)
    for j,p in enumerate(k.pots):
        u=ts[j]
        if h==3 and u>20:add(j+4,p,-.41*(u-21)-.19*d[p].get(s,50))
        if h==5 and u<=20:add(j+4,p,-.21*max(d[p].get(s,50),u),u)
        if h==3 and not need:add(j+4,p,-2,True)
    for j,c in enumerate(k.bridge[:7]):
        u=items.get(c,1)
        p0,p1=(l[c,p]for p in k.pots)
        ds,dq=d[c][s],d[c][q]
        f.extend((1,u==1,u==3,u==5,ds*.08,dq*.08,ds==1,dq==1,p0*.08,p1*.08,min(p0,p1)*.08,
                  min(l[c,g]for g in k.onions)*.08,l[c,k.plates[0]]*.08,c//k.w*.125))
        if feed and h!=1 and u==1 and len(items)<4:add(6+j,c,-.27*ds-.21*min(p0,p1))
        elif not feed and h==1:
            if u==3 and need:add(6+j,c,-.23*ds-.11*min(p0,p1))
            elif u==5 and busy:add(6+j,c,-.25*ds+(1 if lo<7 else -.7))
            elif u==1 and v!=1:add(6+j,c,-2.9-.22*max(ds,dq),True)
    f.extend([0.]*(14*(7-len(k.bridge))))
    c0,c1,c2=(near(c for c in k.counters if c not in k.bridge and items.get(c,1)==w)for w in (1,3,5))
    if h in (3,5) and len(items)<4:add(13,c0,-4)
    if h==1:
        add(14,c1,-1);add(15,c2,-1)
    for c in (a,b,g,c0,c1,c2):f.extend((c is not None,0 if c is None else d[c][s]*.08))
    f.extend([0.]*(192-len(f)))
    return np.asarray(f,'f'),np.asarray(bias,'f'),act
def logits(x,net):
    a,b,c,d,e,f=net
    return (np.maximum(np.maximum(x@a+b,0)@c+d,0)@e+f)[:16]
def choose(e,obs,mode,nets,old):
    if not hasattr(e,'watch'):e.watch=Watch()
    r=e.watch;k=e.k;i=e.role
    z=encode(k,obs)
    r.update(k,z,i)
    t=obs['step']
    a=old(e,obs)
    if r.n<11 or t>=378:return r.sent(a)
    if (mode<7 and r.error()<.15)or(mode>=7 and r.error()>.12):return r.sent(a)
    x,bias,actions=encode17(k,z,i,r,t)
    if mode in (1,7):p=logits(x,nets[0])
    elif mode in (2,8):p=logits(x,nets[1])
    elif mode in (3,9):p=logits(x,nets[-1])
    else:p=.5*(logits(x,nets[0])+logits(x,nets[1]))
    if mode in (5,6,10):bias+=np.array([b==a for b in actions],'f')*(2 if mode!=6 else 4)
    job=int((bias+p).argmax())
    r.prev17=job
    b=actions[job]
    if r.repeat>=4 or r.freeze>=26:return r.sent(a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)
