"""Per-episode counter protocol for separated supply and cooking stations."""
from functools import lru_cache
import numpy as np
from option25 import paths
from track25 import entry,override
SHELF=(7,12,17)
STATIONS=((3,9,23),(5,10,15))
@lru_cache(8)
def load(path):
    with np.load(path,allow_pickle=False)as w:return tuple(w[k]for k in 'AaBbCc')
def logits(x,h,p):
    a=np.tanh(x@p[0]+p[1])
    b=np.tanh(a@p[2]+p[3])
    return (b@p[4]+p[5])[:-1]+h
class Pass:
    def __init__(self,k,z,i):
        self.k=k;self.i=i
        self.side=int(z[i]//4%k.w==1)
        self.count=[[0]*10,[0]*10]
        self.since=[0,0];self.dry=0;self.stuck=0
        self.received=[0]*3;self.given=[0]*3;self.recent=[0]*3;self.lag=[0]*3
        self.last=-1;self.pick=-1;self.tick=0;self.model=None;self.previous=z
    def note(self,z,a,t):
        x=self.previous;self.previous=z
        self.dry+=1;self.last=a
        for k,c in enumerate(SHELF):
            self.lag[k]+=1;self.recent[k]=max(self.recent[k]-1,0)
            if dict(x[5]).get(c)!=dict(z[5]).get(c):self.lag[k]=0
        j=self.i^1
        self.stuck=self.stuck+1 if x[j]//4==z[j]//4 else 0
        for b in range(2):
            j=b^self.i
            self.since[b]+=1
            s=x[j];h=x[j+2];g=z[j+2]
            self.count[b][8]+=int(z[j]//4!=s//4)
            if h==g:continue
            self.since[b]=0
            c=s//4+(-5,5,1,-1)[s%4]
            w=(0 if g==3 else 1 if g==5 else 2 if h==3 and c in self.k.pots else
               3 if g==9 and c in self.k.pots else 4 if h==9 and c in self.k.goals else 5 if h==3 else 6 if h==5 else 7)
            self.count[b][w]+=1
            if 2<=w<=4:self.dry=0
            if b and c in SHELF:
                v=SHELF.index(c)
                if h==1:self.received[v]+=1
                else:self.given[v]+=1
                self.recent[v]=12
        if self.pick==6 or a>=4 or x[2:4]!=z[2:4] or t-self.tick>=5:self.pick=-1
    def features(self,z,t):
        i=self.i;j=1-i;hand=z[i+2];mate=z[j+2]
        ready=min(z[4]);side=self.side
        f=[side,t/400.,t>345,t>368,t>382,min(1.,(400-t)*.04)]
        for k in (i,j):
            p=z[k]
            f.extend((p//20==1,p//20==2,p//20==3))
            f.extend(p%4==d for d in range(4))
            f.extend(z[k+2]==a for a in (1,3,5,9))
        need=waiting=onions=0
        for v in z[4]:
            f.extend((v==0,v==21,v==22,v==23,v<=20,min(20,v)/20.,v<=5,v<=12,v<=2,max(v-20,0)/3.))
            need+=max(0,v-20)
        items=dict(z[5])
        for k,c in enumerate(SHELF):
            g=items.get(c,0)
            f.extend((g==0,g==3,g==5,g==9,min(1.,self.lag[k]/15.),self.lag[k]<3,self.recent[k]/12.,
                     min(1.,self.received[k]*12./(t+20.)),min(1.,self.given[k]*12./(t+20.)),self.received[k]>0,self.given[k]>0,
                     paths(self.k,z[i])[c].d/4.,paths(self.k,z[j])[c].d/4.))
            waiting+=g==5;onions+=g==3
        f.extend((waiting/3.,onions/3.,need/6.,need>0,ready<=20,ready<=20 and waiting==0 and mate!=5,
                  max(z[4])<=20,max(0,need-onions-(hand==3)-(mate==3))*.2))
        for b in range(2):
            u=self.since[b];f.extend((min(1.,u/20.),u>=6,u>=15))
            for k in range(9):
                n=self.count[b][k]
                f.extend((min(1.,n*(2. if k==8 else 11.)/(t+12.)),n!=0))
        f.extend((min(1.,self.dry/26.),min(1.,self.stuck/15.),self.stuck>7,self.stuck>23))
        f.extend(self.last==d for d in range(6))
        f.extend([0.]*(160-len(f)))
        h=[]
        for c in SHELF:
            g=items.get(c,0)
            if hand==1:v=(-.86 if side else 1.45) if g else (-2. if side else -.95)
            else:v=(1.3 if side else -1.4)if not g else -3.
            if not side and hand==1 and ((g==3 and not need)or(g==5 and ready>20)):v-=3.
            if side and hand==1 and g==3 and need>0:v-=1.
            h.append(-50. if hand==9 else v)
        if side:
            h.extend([.95 if hand==1 else -50.]*2)
            h.append((1.4 if ready<=20 and mate!=5 and waiting==0 else -.65)if hand==1 else -50.)
        else:
            h.extend((2.65-(v-21)*.48 if hand==3 and v>20 else 2.75-min(16,v)*.13 if hand==5 and v<=20 else -50.)for v in z[4])
            h.append(3. if hand==9 else -50.)
        h.append(-50. if hand==9 else -.60)
        return np.asarray(f,'f'),np.asarray(h,'f')
    def move(self,z):
        a=self.pick
        if a==6:return 4
        c=SHELF[a]if a<3 else STATIONS[self.side][a-3]
        u=paths(self.k,z[self.i])[c].first
        if u==5:
            hand=z[self.i+2]
            if a<3 and (c in dict(z[5]))!=(hand==1):return 4
            if not self.side and 3<=a<5 and hand==5 and z[4][a-3]>0:return 4
        return u
    def take(self,z,t,p,w=None,style=0):
        if self.pick<0:
            y=logits(*self.features(z,t),p)
            self.pick=int(y.argmax())
            if style and w and (w.pause>=5 or w.dry>=27 and w.same>=11):
                if w.pause%7==5 or self.last==4 and w.pause>2:
                    order=np.argsort(-y)
                    v=int(order[1+int(w.dry>35 and w.pause%4==1)])
                    if y[v]>-24:self.pick=v
            self.tick=t
        return self.move(z)
def choose(e,w,z,t,path,mode):
    if not hasattr(e,'pass25'):e.pass25=Pass(e.k,z,e.role)
    a=e.pass25
    if t:a.note(z,w.last,t)
    if e.active:return
    if mode%10==1:use=w.other(6)or w.pause>=18 or w.dry>36
    elif mode%10==2:use=(t>6 and min(w.bad)>.088*t+.5)or w.pause>=14 or w.dry>32
    elif mode%10==3:
        if (w.dry>=31 or w.pause>=18 or (t>=52 and w.stats[0][4]+w.stats[1][4]<(t-12)/38.)) and not w.strong():a.lock=True
        use=getattr(a,'lock',False)
    elif mode%10==4:use=t>=4 and not w.strong(4)
    else:use=True
    if not use:
        a.pick=-1
        return
    return a.take(z,t,load(path),w,int(mode>=10))
def trial(e,o,old,version,more):
    from pathlib import Path
    path=Path(__file__).resolve().parent/'act'/more[0]/('net'+more[1]+'.npz')
    w,z=entry(e,o)
    u=choose(e,w,z,o['step'],path,version)
    if u is not None:return w.sent(e,override(e,u),3)
    return w.sent(e,old(e,o),0)
