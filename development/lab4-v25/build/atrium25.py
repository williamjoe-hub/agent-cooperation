"""Room-sharing controller learned from trajectories of frozen and noisy partners."""
import numpy as np
from functools import lru_cache
from option25 import paths,closest,FAR
from sprout25 import logits,load
from track25 import entry,override

@lru_cache(4096)
def degree(k,c):
    return sum(c+d in k.floor for d in (-k.w,k.w,1,-1))
@lru_cache(32)
def shelves(k):
    return tuple(c for c in sorted(k.counters)if degree(k,c)>=2)[:4]
def navigate(k,s,q,target,pressure,jam,obst):
    r=paths(k,s).get(target,FAR)
    if r.d==90:return -1
    if r.first==5:return 5
    f=k.moves[s][r.first]//4;other=q//4
    hop=f==other;cross=f==k.moves[q][q%4]//4
    if not hop and not cross and not jam:return r.first
    b=paths(k,s,other).get(target,FAR)
    if b.d<90 and b.first!=r.first and (b.d<=r.d+2*hop+2*pressure+2*jam or hop and obst>=3):return b.first
    if hop and jam and b.d==90:
        best=90;a=-1
        for u,v in enumerate(k.moves[s][:4]):
            c=v//4
            if c in (other,s//4):continue
            score=paths(k,v).get(target,FAR).d-2*degree(k,c)
            if score<best:best=score;a=u
        if a>=0:return a
    if hop and pressure>=1 and obst<4 and b.d>r.d+2:return 4
    if not hop and cross and jam>0 and b.first==r.first:return 4
    return r.first
class Canto:
    def __init__(self,k,z,i):
        self.k=k;self.i=i;self.prev=z
        self.before=[-1,-1];self.last=-1;self.contacts=[0,0];self.still=[0,0];self.hold=[0,0]
        self.got=[[0,0],[0,0]];self.sent=[[0,0],[0,0]]
        self.onpot=[[[0,0],[0,0]]for b in range(2)]
        self.total=[[0]*7,[0]*7];self.trend=[[0.]*7 for b in range(2)]
        self.jam=self.blocked=self.tail=self.failure=self.empty=0
        self.pick=-1;self.tick=0
        self.target=[-1]*12;self.intent=[0]*12
    def note(self,z,a,t):
        x=self.prev;self.prev=z;self.last=a
        i=self.i;k=self.k;self.empty+=1
        self.tail=self.tail+1 if x[i]==z[i] and x[2+i]==z[2+i] else 0
        for b in (0,1):
            j=i^b;s=x[j];r=z[j];h=x[j+2];g=z[j+2]
            moved=s//4!=r//4
            self.still[b]=0 if moved else self.still[b]+1
            self.hold[b]=self.hold[b]+1 if h==g else 0
            self.total[b][6]+=moved
            cur=-1
            if moved:
                self.contacts[b]+=self.before[b]==r//4
                self.before[b]=s//4;cur=6
            if h!=g:
                c=s//4+(-k.w,k.w,1,-1)[s%4]
                pot=c in k.pots;goal=c in k.goals
                cur=0 if g==3 else 1 if g==5 else 2 if h==3 and pot else 3 if g==9 and pot else 4 if h==9 and goal else 5
                if pot or goal:self.empty=0
                if pot:self.onpot[b][k.pots.index(c)][h==5]+=1
                if c in k.counters:
                    if h==1:self.got[b][g==5]+=1
                    else:self.sent[b][h==5]+=1
                u=self.total[b]
                u[0]+=g==3;u[1]+=g==5;u[2]+=h==3 and pot;u[3]+=g==9 and pot
                u[4]+=h==9 and goal;u[5]+=h!=1 and c in k.counters
            self.trend[b]=[v*.963+(r==cur)for r,v in enumerate(self.trend[b])]
        self.failure=self.failure+1 if s==r and h==g else 0
        hit=k.moves[x[i]][a]//4!=z[i]//4
        self.blocked=self.blocked+1 if hit else 0
        self.jam=min(6,self.jam+2)if hit else max(0,self.jam-1)
        if (self.pick>=12 or a>=4 or hit or x[2:4]!=z[2:4] or t-self.tick>=6
                or any((v<=20)!=(u<=20) for v,u in zip(x[4],z[4]))):
            self.pick=-1
    def menu(self,z):
        k=self.k;i=self.i;s=z[i];h=z[i+2]
        p=paths(k,s);need=max(z[4])>20;l=min(z[4])
        stock=dict(z[5]);target=[-1]*12;intent=[0]*12
        for n,c in enumerate(k.onions[:2]):
            if c in p:target[n]=c;intent[n]=3
        for n,group in ((2,k.plates),(5,k.goals)):
            target[n]=min((c for c in group if c in p),key=lambda c:p[c].d,default=-1)
            intent[n]=5 if n==2 else 9
        for n,c in enumerate(k.pots):
            target[3+n]=c;intent[3+n]=3 if z[4][n]>20 else 5
        for n,c in enumerate(shelves(k)):
            if c in p:target[n+6]=c;intent[n+6]=stock.get(c,0)
        d=v=90
        for c in sorted(k.counters):
            if c not in p:continue
            item=stock.get(c)
            if not item:
                cost=3*p[c].d+min(15,closest(k,p[c].end)[int(h==3)])
                if cost<d:d=cost;target[10]=c
            else:
                cost=p[c].d+(-20 if item==9 else 8*int(not need) if item==3 else (-5 if l<=8 else 1) if l<=20 else 8)
                if cost<v:v=cost;target[11]=c;intent[11]=item
        self.target=target;self.intent=intent
    def features(self,z,t):
        self.menu(z)
        k=self.k;i=self.i;j=1-i;hand=z[i+2];mate=z[j+2];q=z[j];s=z[i]
        l=min(z[4]);need=sum(max(0,v-20)for v in z[4]);busy=sum(v<=20 for v in z[4])
        stock=[v for c,v in z[5]];load=stock.count(3);plates=stock.count(5)
        f=[t/400.,t>340,t>367,t>385,min(1.,(400-t)*.022),need/6.,busy*.5,need==0,need==1,load/3.,plates*.5,l<=20,l<=10,l<=3]
        p=paths(k,s);r=paths(k,q)
        for b in (0,1):
            u=z[i^b];v=u//4
            f.extend(v%k.w==c for c in range(1,8))
            f.extend(v//k.w==c for c in range(1,8))
            f.extend(u%4==a for a in range(4))
            f.extend(z[(i^b)+2]==a for a in (1,3,5,9))
            f.extend(min(16,x)*.07 for x in closest(k,u))
            f.extend((degree(k,v)/4.,min(1.,self.hold[b]/23.),self.hold[b]>=10,self.hold[b]>=22,
                      min(1.,self.still[b]/13.),self.still[b]>=3,self.still[b]>=8))
            for a in range(7):
                f.extend((min(1.6,self.total[b][a]*(1.4 if a==6 else 14.)/(t+16.)),
                        min(1.8,self.trend[b][a]*(.057 if a==6 else .6)),self.total[b][a]!=0))
            for a in (0,1):
                f.extend((self.got[b][a]>0,self.sent[b][a]>0,min(1.,self.got[b][a]*27./(t+11.)),min(1.,self.sent[b][a]*27./(t+11.))))
            f.append(min(1.,self.contacts[b]*8./(t+10.)))
        for v in (0,1):
            if v>=len(z[4]):f.extend([0.]*18);continue
            a=z[4][v];c=k.pots[v];u=p.get(c,FAR);g=r.get(c,FAR)
            f.extend((a==0,a==21,a==22,a==23,a<=20,min(20,a)/20.,a<=6,a<=13,a<=2,max(a-20,0)/3.,
                      a<=20 and u.d+2>=a,a<=20 and g.d+2>=a,u.d<=g.d,g.d<=2))
            for b in (0,1):
                for rj in (0,1):f.append(min(1.4,self.onpot[b][v][rj]*32./(t+18.)))
        f.extend((self.jam/6.,min(1.,self.blocked*.33),self.blocked>=1,min(1.,self.tail/9.),min(1.,self.failure/14.),
                  min(1.,self.empty/30.),self.empty>24,self.empty>46,(s//4%k.w-q//4%k.w)/7.,(s//4//k.w-q//4//k.w)/7.))
        f.extend(self.last==a for a in range(6))
        h=[-80.]*18;good=0
        near=any(u//4==q//4 for u in k.moves[s][:4])
        for a,(c,u)in enumerate(zip(self.target,self.intent)):
            if c<0 or c not in p:f.extend([0.]*10);continue
            d=p[c].d;act=p[c].first;hit=k.moves[s][act]//4==q//4;x=-80.
            if a<2 and hand==1:x=2.5-.28*d-2.3*(need<1)-1.2*(mate==3 and need==1)
            if a==2 and hand==1:x=((3.1 if l<=12 else 2.1) if l<=20 else -1.15)-.23*d-2.1*(mate==5)
            if a in (3,4) and hand==u:
                v=z[4][a-3]
                x=4.3-(v-21)*.83-.29*d if u==3 else 4.9-max(v,d)*.31
            if a==5 and hand==9:x=6.
            if 6<=a<=11 and hand!=9:
                if hand!=1 and not u and a!=11:
                    spare=(not need or need==1 and mate==3)if hand==3 else(not busy or busy==1 and mate==5)
                    x=(2. if spare else (-2.6 if a==10 else -1.92))-.4*d
                if hand==1 and u:
                    x=(5.8 if u==9 else (3.1 if busy and mate!=5 else -1.6)if u==5 else 2.7 if need else -1.5)-.34*d
            if x>-20. and hit:x-=.72
            h[a]=x;good+=x>-1.
            f.extend((1,u==3,u==5,u==9,min(16,d)*.067,min(16,r.get(c,FAR).d)*.067,hit,act==5,
                      k.moves[s][act]//4==k.moves[q][q%4]//4,x>-20.))
        fight=near or self.blocked or self.jam or self.empty>20
        h[12]=(-1. if self.blocked else -3.3)if fight else -80.
        h[13]=-3. if good else -.86
        for a,v in enumerate(k.moves[s][:4]):
            c=v//4
            f.extend((c==q//4,c==s//4,c==k.moves[q][q%4]//4,degree(k,c)/4.))
            if c!=s//4 and c!=q//4:h[14+a]=(-1.2 if self.blocked else -3.1) if fight else (-5.8 if good else -2.7)
        f.extend([0.]*(336-len(f)))
        return np.asarray(f,'f'),np.asarray(h,'f')
    def move(self,z,t):
        a=self.pick;i=self.i;s=z[i];q=z[1-i];k=self.k
        if a==12:
            opt=4;price=-1
            for j,v in enumerate(k.moves[s][:4]):
                c=v//4
                if c in (s//4,q//4):continue
                value=5*degree(k,c)+(j+t//6)%4+(c!=k.moves[q][q%4]//4)*4
                if value>price:opt=j;price=value
            return opt
        if a>=13:return 4 if a==13 else a-14
        c=self.target[a]
        if c<0:return -1
        if a>=6 and self.intent[a]!=dict(z[5]).get(c,0):return -1
        if a in (3,4) and (z[4][a-3]>20)!=(z[i+2]==3):return -1
        u=navigate(k,s,q,c,self.blocked,self.jam,self.still[1])
        if u==5 and a in (3,4) and z[i+2]==5 and z[4][a-3]>0:return 4
        return u
    def take(self,z,t,p):
        u=self.move(z,t)if self.pick>=0 else -1
        if u>=0:return u
        y=logits(*self.features(z,t),p)
        self.pick=int(y.argmax());self.tick=t
        u=self.move(z,t)
        return u if u>=0 else 4
def trial(e,o,old,version,more):
    from pathlib import Path
    path=Path(__file__).resolve().parent/'act'/more[0]/('net'+more[1]+'.npz')
    w,z=entry(e,o);t=o['step']
    if not hasattr(e,'atrium25'):e.atrium25=Canto(e.k,z,e.role)
    a=e.atrium25
    if t:a.note(z,w.last,t)
    use=(w.other(7)or w.pause>9 or w.dry>33)if version==1 else (t>=8 and not w.strong(8))if version==2 else True
    if not e.active and use:
        x=a.take(z,t,load(path))
        return w.sent(e,override(e,x),5)
    a.pick=-1
    return w.sent(e,old(e,o),0)
