"""Observer and policy for long counter transfers."""
from option25 import paths
from sprout25 import Pass,load
from track25 import entry,override
import numpy as np
SHELF=(13,22,31,40,49,58,67)
STATIONS=((6,78,7),(45,9,-1))
class Long(Pass):
    def __init__(self,k,z,i):
        self.k=k;self.i=i
        self.side=int(z[i]//4%9<4)
        self.count=[[0]*7 for _ in range(2)]
        self.still=[0,0];self.hold=[0,0];self.since=0
        self.received=[[0,0]for _ in SHELF];self.given=[[0,0]for _ in SHELF]
        self.recent=[0]*7;self.lag=[0]*7;self.last=-1;self.pick=-1;self.tick=0;self.previous=z
    def note(self,z,a,t):
        x=self.previous;self.previous=z;self.since+=1;self.last=a
        for b in range(2):
            j=b^self.i
            s=x[j];h=x[2+j];g=z[2+j]
            self.still[b]=self.still[b]+1 if s//4==z[j]//4 else 0
            self.hold[b]=self.hold[b]+1 if h==g else 0
            self.count[b][6]+=s//4!=z[j]//4
            c=s//4+(-9,9,1,-1)[s%4]
            if g==h:continue
            pot=c in self.k.pots;end=c in self.k.goals
            v=self.count[b]
            v[0]+=g==3;v[1]+=g==5;v[2]+=h==3 and pot;v[3]+=g==9 and pot
            v[4]+=h==9 and end;v[5]+=h!=1 and c in self.k.counters
            if pot or end:self.since=0
        old=dict(x[5]);new=dict(z[5])
        for k,w in enumerate(SHELF):
            self.lag[k]=self.lag[k]+1 if old.get(w)==new.get(w)else 0
            self.recent[k]=max(self.recent[k]-1,0)
            if c==w and h!=g:
                if h==1:self.received[k][g==5]+=1
                else:self.given[k][h==5]+=1
                self.recent[k]=22
        if self.pick==10 or a>=4 or x[2:4]!=z[2:4] or t-self.tick>=6:self.pick=-1
    def features(self,z,t):
        i=self.i;j=i^1;hand=z[i+2];mate=z[j+2];side=self.side
        l=min(z[4]);hot=z[4][1]<z[4][0]
        f=[side,t/400.,t>350,t>370,t>386,min(1.,(400-t)*.025)]
        for k in (i,j):
            s=z[k];y=s//36;col=s//4%9
            f.extend(((y-4)*.3333,(col-4)*.3333))
            f.extend(y==v for v in range(1,8))
            f.extend(min(col,8-col)==v for v in (1,2,3))
            f.extend(s%4==d for d in range(4))
            f.extend(z[k+2]==g for g in (1,3,5,9))
        waiting=count=need=0
        for v in z[4]:
            f.extend((v==0,v==21,v==22,v==23,v<=20,min(20,v)/20.,v<=5,v<=12,v<=2,max(v-20,0)/3.))
            need+=max(0,v-20)
        mine=paths(self.k,z[i]);theirs=paths(self.k,z[j]);supply=dict(z[5])
        for k,c in enumerate(SHELF):
            g=supply.get(c,0)
            f.extend((g==0,g==3,g==5,g==9,min(1.,self.lag[k]/26.),self.lag[k]<4,self.recent[k]/22.))
            for r in (0,1):f.extend((min(1.,self.received[k][r]*25./(t+30.)),min(1.,self.given[k][r]*25./(t+30.))))
            f.extend((mine[c].d/10.,theirs[c].d/10.,mine[c].d<=3,theirs[c].d<=3))
            waiting+=g==5;count+=g==3
        f.extend((waiting/2.,count/3.,need/6.,need>0,l<=20,l<=20 and waiting==0 and mate!=5,max(z[4])<=20,
                  max(0,need-count-(hand==3)-(mate==3))*.2))
        for b in (0,1):
            f.extend((min(1.,self.hold[b]/24.),self.hold[b]>=9,self.hold[b]>=19,
                      min(1.,self.still[b]/16.),self.still[b]>=6,self.still[b]>=15))
            for k,n in enumerate(self.count[b]):
                f.extend((min(1.,n*(1.5 if k==6 else 14.)/(t+14.)),n!=0))
        f.extend((min(1.,self.since/32.),self.since>26,self.since>43))
        f.extend(self.last==a for a in range(6));f.extend([0.]*(248-len(f)))
        h=[]
        for k,c in enumerate(SHELF):
            g=supply.get(c,0);d=mine[c].d
            if hand==1:v=(-1.7 if side else 2.7) if g else (-3. if side else -1.5)
            else:v=(2.8 if side else -2.2)if not g else -4.
            v-=.55*d
            if not side and hand==1 and g==3 and need==0:v-=4.8
            if not side and hand==1 and g==5:v+=-5. if l>20 else 1.5 if l<7 else 0.
            if side and hand==1 and g==3 and need>0:v-=2.
            if side and hand!=1 and not g:v-=.17*abs(k-((6 if hot else 0)if hand==5 else (0 if z[4][0]>20 else 6)))
            h.append(-50. if hand==9 else v)
        if side:
            h.append(1.85-.22*mine[45].d-(1. if count>=need and need>0 else 0.) if hand==1 else -50.)
            h.append((2.9 if l<=20 and mate!=5 and not waiting else -1.65)-.22*mine[9].d if hand==1 else -50.)
            h.append(-50.)
        else:
            for c,v in zip((6,78),z[4]):
                d=mine[c].d
                h.append(4.1-(v-21)*.55-.32*d if hand==3 and v>20 else 4.4-max(d,v)*.32 if hand==5 and v<=20 else -50.)
            h.append(4. if hand==9 else -50.)
        h.append(-50. if hand==9 else -1.6)
        return np.asarray(f,'f'),np.asarray(h,'f')
    def move(self,z):
        a=self.pick
        if a==10:return 4
        c=SHELF[a] if a<7 else STATIONS[self.side][a-7]
        if c<0:return 4
        u=paths(self.k,z[self.i])[c].first
        if u==5:
            hand=z[self.i+2]
            if a<7 and (c in dict(z[5]))!=(hand==1):return 4
            if not self.side and 7<=a<9 and hand==5 and z[4][a-7]>0:return 4
        return u
def choose(e,w,z,t,path,mode):
    if not hasattr(e,'span25'):e.span25=Long(e.k,z,e.role)
    a=e.span25
    if t:a.note(z,w.last,t)
    if e.active:return
    if mode%10==1:use=w.other(7)or w.pause>=18 or w.dry>43
    elif mode%10==2:use=(t>6 and min(w.bad)>.088*t+.5)or w.pause>=14 or w.dry>37
    elif mode%10==3:
        if (w.dry>=41 or w.pause>=18 or (t>=69 and w.stats[0][4]+w.stats[1][4]<(t-18)/56.)) and not w.strong():a.lock=True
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
    if u is not None:return w.sent(e,override(e,u),4)
    return w.sent(e,old(e,o),0)
