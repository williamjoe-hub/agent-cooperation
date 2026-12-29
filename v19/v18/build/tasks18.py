"""Assign a workstation and stay on task through transient changes in the teammate's pose."""
import numpy as np
from functools import lru_cache
from chef14 import static
from memory16 import Evidence
from dynamics import encode

def weights(x):
    assert x.shape==(19096,)
    a,b,c,d,e,f=np.split(x,(13312,13376,17472,17536,19072))
    return a.reshape(208,64),b,c.reshape(64,64),d,e.reshape(64,24),f

def infer(w,x):
    a,b,c,d,e,f=w
    return (np.maximum(np.maximum(x@a+b,0)@c+d,0)@e+f)[:15]

@lru_cache(128)
def shared(k):
    return tuple(c for c in k.counters if sum(d==1 for d in k.dist[c].values())>1)

@lru_cache(16384)
def shelves(k,s,q,ts,items):
    a,b,g,_,near=static(k,s)
    stock=dict(items)
    c=next((f for f in near if stock.get(f)==3),None)
    d=next((f for f in near if stock.get(f)==5),None)
    e=next((f for f in near if f not in stock),None)
    best=alt=9999
    share=other=None
    for f in shared(k):
        if f in stock:continue
        ds,dq=k.dist[f][s],k.dist[f][q]
        for po,u in zip(k.pots,ts):
            pen=u-21 if u>20 else 4
            price=4*ds+2*dq+6*k.link[f,po]+pen*4
            park=4*ds+2*k.link[f,a]+4*k.link[f,po]+pen*3
            if price<best:share,best=f,price
            if park<alt:other,alt=f,park
    return a,b,g,c,d,e,share,other

def features(k,z,i,r,t):
    s,q,h,y,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    p,v=ts;lo=min(ts)
    need=max(0,p-20)+max(0,v-20);busy=(p<=20)+(v<=20)
    a,b,g,c,d,e,share,other=shelves(k,s,q,ts,items)
    on=sum(w==3 for _,w in items);pl=sum(w==5 for _,w in items)
    x=[u==typ for u in (h,y)for typ in (1,3,5,9)]
    for u in ts:x.extend((u==0,u==21,u==22,u==23,u<=20,min(20,u)*.05,u<=6))
    x.extend((need/6,not need,need==1,busy*.5,i,k.ring,t>=366,min(60,400-t)/60,on*.5,pl*.5))
    for u in (s,q):x.extend((u//4%k.w*.125,u//4//k.w*.125,u%4==0,u%4==1,u%4==2,u%4==3))
    x.extend(min(30,u)/30 for u in (r.idle,r.held,r.stall,r.freeze,r.clash,r.quiet,r.since16,r.overdue))
    x.extend(w*(.05 if j==0 else .15 if j in (1,9)else .3) for j,w in enumerate(r.rates))
    x.extend(w*.35 for w in r.intent)
    x.extend(u==r.job for u in range(16))
    for m in k.moves[s][:4]:x.extend((m//4==q//4,m//4==s//4))
    ds=k.dist
    for f in (a,b,g,*k.pots,c,d,e,share,other):
        if f is None:x.extend([0.]*9)
        else:
            m=k.first[f][s]
            x.extend((1,min(ds[f][s],20)*.0625,min(ds[f][q],20)*.0625,m==5,k.moves[s][m]//4==q//4,m==0,m==1,m==2,m==3))
    for po,u in zip(k.pots,ts):
        x.extend((k.pot_cost[po]*.1,min(k.link[po,goal] for goal in k.goals)*.1,k.link[b,po]*.0625,k.link[a,po]*.0625,
                  ds[po][s]<ds[po][q],u<=ds[b][s]+k.link[b,po],u<=ds[po][s]))
        x.extend(.0625*k.link[f,po] if f is not None else 0 for f in (c,share,other))
    assert len(x)<=208
    x.extend([0.]*(208-len(x)))
    dest=[None]*15;bias=[-100.]*15
    def add(j,f,w):
        if f is None:return
        act=k.first[f][s];dest[j]=f
        bias[j]=w-.12*ds[f][s]+.35*(act==5)-.7*(k.moves[s][act]//4==q//4)
    if h==1:
        if need or y==5:add(0,a,0 if need else -1.8);add(5,c,.2 if need else -1)
        if busy or lo==21:
            w=(.8 if lo<=ds[b][s]+6 else -.4)if busy else -2.3
            if y==5 and busy<2:w-=1.9
            add(1,b,w);add(6,d,w+.16)
    elif h==9:add(2,g,2)
    else:
        for j,(po,u) in enumerate(zip(k.pots,ts)):
            if h==3 and u>20:add(3+j,po,.5-.8*(u-21))
            if h==5 and u<=20:add(3+j,po,1-.14*max(0,u-ds[po][s]))
        if on+pl<3:
            add(7,e,.2 if (not need if h==3 else not busy)else -3.2)
            if h==3 and on<2 and need:
                if share!=e:add(8,share,-1.95)
                if other not in (e,share):add(9,other,-2)
    bias[10]=-1.35 if h==5 and 0<lo<=7 else -3.2
    for m,n in enumerate(k.moves[s][:4]):
        if n//4 not in (s//4,q//4):bias[11+m]=-1.2 if r.clash or r.stall>=3 else -4.1
    if h==3 and y!=3 and on==0 and need and share is not None and share==e and dest[7] is not None:bias[7]=max(bias[7],-1.9)
    return np.asarray(x,'f'),np.asarray(bias,'f'),dest

def walk(k,s,ts,j,f):
    if j>=10:return 4 if j==10 else j-11
    a=k.first[f][s]
    return 4 if a==5 and j in (3,4)and 0<ts[j-3]<=20 else a

class Journal(Evidence):
    def __init__(self):
        super().__init__()
        self.job,self.life,self.cell=16,0,None
        self.loads=self.plated=self.drops=self.orders=self.peer_orders=0
        self.touch=self.flat=self.pause18=0
        self.blocks=0
        self.seen={}
    def update(self,k,z,i):
        o=self.old
        super().update(k,z,i)
        if o is None:return
        q,x,y,j,f=z[1-i],z[i+2],z[3-i],self.job,self.cell
        self.blocks+=int(self.clash!=0)
        self.loads+=int(o[3-i]==3 and y==1 and o[5]==z[5])
        self.drops+=int(o[3-i]==3 and y==1 and o[5]!=z[5])
        self.plated+=int(o[3-i]==5 and y==9)
        self.peer_orders+=int(o[3-i]==9 and y==1 and o[5]==z[5])
        diff=int(o[i+2]==9 and x==1)+int(o[3-i]==9 and y==1)
        self.orders+=diff
        self.flat=self.flat+1 if o[4]==z[4] and not diff else 0
        self.pause18=self.pause18+1 if not diff else 0
        if self.life:
            if self.clash or not self.freeze or self.stall>4 or (not self.held and self.life<=8):self.life=0
            elif j in (3,4) and (z[4][j-3]>20)!=(x==3):self.life=0
            elif j in (5,6) and dict(z[5]).get(f)!=(3 if j==5 else 5):self.life=0
            elif 7<=j<10 and f in dict(z[5]):self.life=0

def choose(r,k,z,i,t,nets,mode,prev):
    s=z[i]
    if not r.life:
        x,bias,dest=features(k,z,i,r,t)
        logits=infer(nets[0],x)
        if len(nets)>1:logits=.5*(logits+infer(nets[1],x))
        v=bias+logits
        if mode in (4,5,6,7):
            for j in range(15):
                if bias[j]>-90 and walk(k,s,z[4],j,dest[j])==prev:
                    v[j]+={4:1.4,5:3.,6:6.,7:9.}[mode]
        if r.stall>=2 or r.repeat>=2:
            for j in range(15):
                if bias[j]>-90 and walk(k,s,z[4],j,dest[j])==r.last:
                    if z[i+2]==5 and 0<min(z[4])<=20 and r.freeze<22:continue
                    v[j]-=min(12,1.5*max(r.stall,r.repeat))
        r.job=int(v.argmax());r.cell=dest[r.job]
        r.life=11 if r.job<10 else 1
    r.life-=1
    return walk(k,s,z[4],r.job,r.cell)
