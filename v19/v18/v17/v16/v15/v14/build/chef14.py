"""NumPy deployment of the action prior and PPO actor. All memory is episode local."""
from functools import lru_cache
import numpy as np

class History:
    def __init__(self):
        self.idle=self.held=self.stall=self.freeze=0
        self.events=self.service=0.
        self.last=self.prior=4
        self.old=None
        self.recent={}
        self.repeat=0
    def see(self,z,i):
        o=self.old
        self.old=z
        if o is None:return
        j=1-i
        self.idle=self.idle+1 if o[j]//4==z[j]//4 else 0
        self.held=self.held+1 if o[2+j]==z[2+j] else 0
        self.freeze=self.freeze+1 if o[2+i]==z[2+i] else 0
        self.stall=self.stall+1 if o[i]//4==z[i]//4 and self.freeze else 0
        self.events=.96*self.events+int(not self.held)
        self.service=.98*self.service+int(o[2+j]==5 and z[2+j]==9)
        if not self.held or not self.freeze or o[4]!=z[4]:self.recent.clear()
        self.repeat=self.recent[z]=self.recent.get(z,0)+1
    def sent(self,a):
        self.prior,self.last=self.last,a
        return a

def weights(flat):
    w=flat.astype(np.float32,copy=False)
    assert w.shape==(144*64+64+64*64+64+64*8+8,)
    a,b,c,d,e,f=np.split(w,[9216,9280,13376,13440,13952])
    return a.reshape(144,64),b,c.reshape(64,64),d,e.reshape(64,8),f

@lru_cache(8192)
def static(k,s):
    d=k.dist
    def closest(row):
        return min((c for c in row if s in d[c]),key=lambda c:d[c][s])
    a,b,g=map(closest,(k.onions,k.plates,k.goals))
    return a,b,g,s//4+(-k.w,k.w,1,-1)[s%4],tuple(sorted((f for f in k.counters if s in d[f]),key=lambda f:d[f][s]))
def features(k,z,i,r,t):
    s,q,x,y=z[i],z[1-i],z[i+2],z[3-i]
    ts,items=z[4],dict(z[5])
    p=ts[0];v=ts[1]if len(ts)>1 else 24
    lo=min(ts);need=sum(max(v-20,0)for v in ts);busy=sum(v<=20 for v in ts)
    a,b,g,f0,shelves=static(k,s)
    on=pl=0;c=d=e=-1
    if items:
        for f in shelves:
            if items.get(f)==3:
                if c<0:c=f
                on+=1
            if items.get(f)==5:
                if d<0:d=f
                pl+=1
    if x in (3,5):e=next((f for f in shelves if f not in items),-1)
    targets=(a,b,g,k.pots[0],k.pots[1] if len(ts)==2 else -1,c,d,e)
    X=[h==typ for h in (x,y) for typ in (1,3,5,9)]
    for u in (p,v):
        X.extend((u==0,u==21,u==22,u==23,u==24,u<=20,min(20,u)*.05,u<=6))
    X.extend((need/6,busy*.5,need==0,need==1,lo<=2,t>=370,min(40,400-t)*.025,i))
    for h in (s,q):
        X.extend(((h//4%k.w)*.125,(h//4//k.w)*.125,h%4==0,h%4==1,h%4==2,h%4==3))
    X.extend((k.ring,on*.5,pl*.5,r.events*.25,r.service*.5))
    X.extend(min(16,h)*.0625 for h in (r.idle,r.held,r.stall,r.freeze))
    X.extend(r.last==m for m in range(6))
    X.append(r.prior==r.last)
    dist=k.dist
    for f in targets:
        if f<0:X.extend((0,0,0))
        else:X.extend((min(16,dist[f][s])*.0625,min(16,dist[f].get(q,50))*.0625,dist[f][s]==1))
    for po,u in ((k.pots[0],p),(k.pots[-1],ts[-1] if len(ts)>1 else 23)):
        X.extend((k.pot_cost[po]*.1,min(k.link[po,w]for w in k.goals)*.1,min(16,k.link[b,po])*.0625,
                  min(16,k.link[a,po])*.0625,u<=dist[b][s]+k.link[b,po],u<=dist[po][s]))
    moves=k.moves[s][:4]
    for w in moves:
        X.extend((w//4==s//4,w//4==q//4))
        X.extend(f>=0 and dist[f][w]<dist[f][s] for f in targets)
    X.extend(f>=0 and k.first[f][s]==5 for f in targets)
    bias=[-3.8]*6
    def bump(f,val,wait=False):
        if f<0:return
        m=k.first[f][s]
        if wait and m==5:m=4
        row=dist[f]
        for h,w in enumerate(moves):
            if row[w]<row[s]:bias[h]=max(bias[h],val-1.5)
        bias[m]=max(bias[m],val+.7*(m==5))
    serve=(.4 if lo<=dist[b][s]+5 else -.8) if busy and y!=5 else -2.1
    if x==9:bump(g,1.2)
    if x==1:
        if need or y==5:bump(a,0 if need else -1.5);bump(c,.15)
        if busy:bump(b,serve);bump(d,serve+.2)
    if x in (3,5):
        match=need if x==3 else busy
        for po,u in zip(k.pots,ts):
            if (x==3)==(u>20):bump(po,-.35*(u-21)if x==3 else -.05*u,x==5 and u)
            elif not match and x==3 and u==lo:bump(po,-.6,True)
        if not match:bump(e,-.5)
    bias[4]=max(bias[4],-2.6)
    ok=(f0 in (a,b) or f0 in items) if x==1 else f0 in k.goals if x==9 else (
       f0 in k.pots and (ts[k.pots.index(f0)]>20 if x==3 else ts[k.pots.index(f0)]==0)
       or f0 in k.counters and f0 not in items and len(items)<3)
    if not ok:bias[5]=-100.
    for m,w in enumerate(moves):
        if w//4==q//4:bias[m]-=2.4
        if w//4==s//4 and (w==s or bias[m]<=-3.79):bias[m]=-100.
    return np.asarray(X,np.float32),np.asarray(bias,np.float32)

def logits(k,z,i,r,t,actor):
    x,bias=features(k,z,i,r,t)
    w,b,v,d,c,f=actor
    h=np.maximum(x@w+b,0)
    out=np.maximum(h@v+d,0)@c+f
    return bias+out[:6]

