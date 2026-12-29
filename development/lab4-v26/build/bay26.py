"""Relative shelf scoring on separated rooms. Distances account for final facing and handoffs."""
from functools import lru_cache
import numpy as np
from option25 import paths
from sprout25 import load,logits
from track25 import entry,override
@lru_cache(24)
def arrangement(k):
    cells=tuple(sorted(k.bridge));rows=len(cells)
    if k.w not in (7,9)or rows not in (5,7) or len(k.pots)!=2 or len(k.plates)!=1 or len(k.onions)!=1 or len(k.goals)!=1:return
    if cells!=tuple(k.w*(r+1)+k.w//2 for r in range(rows)):return
    home=(k.pots+(k.goals[0],),(k.onions[0],k.plates[0],-1))
    cost=[]
    for b in (0,1):
        table=[]
        for c in cells:
            s=(c+(-1 if b else 1))*4+(2 if b else 3)
            if s//4 not in k.floor:return
            p=paths(k,s)
            if any(w>=0 and w not in p for w in home[b]):return
            table.append(tuple(p[w].d if w>=0 else 0 for w in home[b]))
        cost.append(tuple(table))
    private=tuple(sorted(c for c in k.counters if c%k.w!=k.w//2))
    return cells,tuple(cost),home,private
class Bay:
    def __init__(self,k,z,i):
        self.k=k;self.i=i
        self.side=int(z[i]//4%k.w<k.w//2)
        self.cells,self.cost,self.home,self.private=arrangement(k)
        self.count=[[0]*7 for _ in range(2)]
        self.still=[0,0];self.hold=[0,0];self.since=0
        self.received=[[0,0]for _ in self.cells];self.given=[[0,0]for _ in self.cells]
        self.recent=[0]*7;self.lag=[0]*7;self.last=-1;self.pick=-1;self.tick=0;self.previous=z
        self.privateHit=0;self.lastpoint=-1
    def note(self,z,a,t):
        x=self.previous;self.previous=z;self.since+=1;self.last=a
        width=self.k.w
        for b in range(2):
            j=b^self.i;s=x[j];h=x[2+j];g=z[2+j]
            self.still[b]=self.still[b]+1 if s//4==z[j]//4 else 0
            self.hold[b]=self.hold[b]+1 if h==g else 0
            self.count[b][6]+=s//4!=z[j]//4
            c=s//4+(-width,width,1,-1)[s%4]
            if g==h:continue
            pot=c in self.k.pots;end=c in self.k.goals
            v=self.count[b]
            v[0]+=g==3;v[1]+=g==5;v[2]+=h==3 and pot;v[3]+=g==9 and pot
            v[4]+=h==9 and end;v[5]+=h!=1 and c in self.k.counters
            if pot or end:self.since=0
            if not b and c in self.k.counters:
                self.lastpoint=c
                if c%width!=width//2:self.privateHit+=1
        old=dict(x[5]);new=dict(z[5])
        for k,w in enumerate(self.cells):
            self.lag[k]=self.lag[k]+1 if old.get(w)==new.get(w)else 0
            self.recent[k]=max(self.recent[k]-1,0)
            if c==w and h!=g:
                if h==1:self.received[k][g==5]+=1
                else:self.given[k][h==5]+=1
                self.recent[k]=22
        if self.pick==11 or a>=4 or x[2:4]!=z[2:4] or t-self.tick>=5:self.pick=-1
    def features(self,z,t):
        i=self.i;j=1-i;hand=z[2+i];mate=z[2+j];side=self.side
        home=self.home;width=self.k.w
        cells=self.cells;cost=self.cost
        wait=count=0;need=sum(max(0,x-20) for x in z[4]);l=min(z[4])
        mine=paths(self.k,z[i]);theirs=paths(self.k,z[j])
        source=mine if side else theirs;cook=theirs if side else mine
        who=(j,i)if side else (i,j)
        f=[side,t/400.,t>340,t>365,t>383,min(1.,(400-t)*.03),width==7,len(cells)==5]
        for k in who:
            p=z[k];v=p//4
            f.extend((v//width/8.,min(v%width,width-1-v%width)/4.))
            f.extend(p%4==a for a in range(4))
            f.extend(z[k+2]==g for g in (1,3,5,9))
        f.extend((source[home[1][0]].d/12.,source[home[1][1]].d/12.,cook[home[0][2]].d/12.))
        def cycle(b,u,v):
            start=(source if b else cook)[home[b][u]].end
            return paths(self.k,start)[home[b][v]].d
        f.append(cycle(1,0,1)/12.)
        prices=[cook[c].d*2+cycle(0,x,2)+max(0,z[4][x]-20)*3 for x,c in enumerate(self.k.pots)]
        self.order=order=(1,0)if prices[1]<prices[0]else (0,1)
        for u in order:
            c=self.k.pots[u];p=z[4][u]
            f.extend((p==0,p==21,p==22,p==23,p<=20,min(20,p)/20.,p<=6,p<=13,p<=3,max(p-20,0)/3.,
                      cook[c].d/12.,cook[c].d>=p,cook[c].d<=2,cycle(0,u,1-u)/12.,cycle(0,u,2)/12.,cycle(0,2,u)/12.))
        values=[];stock=dict(z[5]);h=[-80.]*12
        for k,c in enumerate(cells):
            g=stock.get(c,0);wait+=g==5;count+=g==3
            stuff=hand if hand!=1 else (g or mate)
            nextd=15
            for b,p in enumerate(z[4]):
                dist=cost[0][k][b]
                if stuff==3 and p>20:nextd=min(nextd,dist+(p-21)*3)
                if stuff==5 and p<=20:nextd=min(nextd,dist+max(0,p-10)//3)
                if stuff==1:nextd=min(nextd,dist)
                if stuff==9:nextd=cost[0][k][2]
            obstacle=(0 if g else 70)if hand==1 else (74 if g else 0)
            val=obstacle+4*mine[c].d+nextd*3+(2*theirs[c].d+cost[1][k][0]*2 if side else 0)
            if hand==1 and g==5 and l<=8:val-=20
            values.append(val)
        rank=sorted(range(len(cells)),key=values.__getitem__)
        self.targets=targets=[-1]*8
        for m,k in enumerate(rank):
            c=cells[k];g=stock.get(c,0);d=mine[c].d;targets[m]=c
            f.extend((1,g==0,g==3,g==5,g==9,min(1.,self.lag[k]/27.),self.lag[k]<4,self.recent[k]/22.))
            for r in (0,1):f.extend((min(1.,self.received[k][r]*25./(t+30.)),min(1.,self.given[k][r]*25./(t+30.))))
            f.extend((d/10.,theirs[c].d/10.,d<=3,theirs[c].d<=3))
            f.extend(cost[0][k][b]/11. for b in order)
            f.extend((cost[0][k][2]/11.,cost[1][k][0]/11.,cost[1][k][1]/11.,c==self.lastpoint,values[k]*.008))
            if hand==1:v=(-1.85 if side else 3.6)if g else (-3. if side else -1.5)
            else:v=(3.3 if side else -1.8)if not g else -4.
            v-=.43*d+.28*m
            if not side and hand==1 and g==3 and need==0:v-=4.6
            if not side and hand==1 and g==5:v+=-5. if l>20 else 1.45 if l<7 else 0.
            if not side and hand==1 and g==9:v+=3.3
            if side and hand==1 and g==3 and need>0:v-=2.
            h[m]=-80. if hand==9 else v
        f.extend([0.]*((7-len(rank))*23))
        best=200
        for c in self.private:
            if c not in mine:continue
            g=stock.get(c)
            if (hand==1)!=bool(g):continue
            d=mine[c].d*4
            if g==3 and need==0 or g==5 and l>20:d+=42
            if d<best:best=d;targets[7]=c
        self.items=[stock.get(c,0) for c in targets]
        f.extend((targets[7]!=-1,self.items[7]==3,self.items[7]==5,min(best,60)/50.,self.privateHit!=0))
        if best<200 and hand!=9:h[7]=(-1.85 if hand==1 and side else 1.7 if hand==1 else -2.6)-.1*best
        f.extend((wait/2.,count/3.,need/6.,need>0,l<=20,l<=20 and wait==0 and mate!=5,max(z[4])<=20,
                  max(0,need-count-(hand==3)-(mate==3))*.2))
        for b in (0,1):
            f.extend((min(1.,self.hold[b]/24.),self.hold[b]>=9,self.hold[b]>=19,
                      min(1.,self.still[b]/16.),self.still[b]>=6,self.still[b]>=15))
            for k,n in enumerate(self.count[b]):
                f.extend((min(1.,n*(1.5 if k==6 else 14.)/(t+14.)),n!=0))
        f.extend((min(1.,self.since/32.),self.since>26,self.since>43))
        f.extend(self.last==a for a in range(6));f.extend([0.]*(304-len(f)))
        if side:
            if hand==1:
                h[8]=2.25-.22*mine[home[1][0]].d-(1. if count>=need and need>0 else 0.)
                h[9]=(3.4 if l<=20 and mate!=5 and not wait else -1.5)-.22*mine[home[1][1]].d
        else:
            for n,b in enumerate(order):
                v=z[4][b];d=mine[home[0][b]].d
                if hand==3 and v>20:h[n+8]=4.1-(v-21)*.64-.34*d
                if hand==5 and v<=20:h[n+8]=4.2-max(d,v)*.32
            if hand==9:h[10]=4.
        if hand!=9:h[11]=-1.65
        return np.asarray(f,'f'),np.asarray(h,'f')
    def move(self,z,t):
        a=self.pick
        if a==11:return 4
        c=self.targets[a]if a<8 else self.home[self.side][a-8 if self.side or a==10 else self.order[a-8]]
        if c<0:return -1
        stock=dict(z[5])
        if a<8 and stock.get(c,0)!=self.items[a]and t>self.tick:return -1
        u=paths(self.k,z[self.i])[c].first
        if u==5:
            h=z[2+self.i]
            if a<8 and (c in stock)!=(h==1):return 4
            if not self.side and 8<=a<10 and h==5 and z[4][self.order[a-8]]>0:return 4
        return u
    def take(self,z,t,p,shake=False):
        u=self.move(z,t)if self.pick>=0 else -1
        if u>=0:return u
        x,h=self.features(z,t);y=logits(x,h,p)
        q=int(y.argmax())
        if shake and (self.since>42 and self.since%7==2 or self.still[0]>=6 and self.still[0]%4==2):
            y[q]-=100;alt=int(y.argmax())
            if h[alt]>-40:q=alt
        self.pick=q;self.tick=t
        a=self.move(z,t)
        return a if a>=0 else 4
def control(e,o,old,weights,version=1):
    k=e.k
    if not k.bridge or arrangement(k) is None:return old(e,o)
    w,z=entry(e,o)
    t=o['step']
    if not hasattr(e,'bay26'):e.bay26=Bay(k,z,e.role)
    a=e.bay26
    if t:a.note(z,w.last,t)
    if not e.active:
        if not hasattr(a,'policy'):
            bad=min(w.bad)
            jam=w.dry>39 or w.pause>=11
            safe=not w.strong(6)
            if version==0:switch=t>=10
            elif version==1:switch=t>=8 and safe and (bad>=max(2,t*.23)or bad>=4 and w.other()or jam and bad>1)
            elif version==2:switch=t>=8 and safe and (bad>=max(3,t*.35)or jam and bad>1)
            elif version==3:switch=t>=14 and safe and (bad>=max(5,t*.40)or jam and bad>=3)
            else:switch=False
            if switch:
                a.policy,a.when=weights(a.side),t
                e.debug26={'first':t,'side':int(a.side),'errors':int(bad),'pause':int(w.pause),'dry':int(w.dry)}
        if hasattr(a,'policy'):
            x=a.take(z,t,a.policy)
            e.hits26=getattr(e,'hits26',0)+1
            return w.sent(e,override(e,x),7)
    a.pick=-1
    return w.sent(e,old(e,o),0)
def trial(e,o,old,version,more):
    from pathlib import Path
    def weights(side):
        tag=more[0 if side else 1]
        name,n=tag.split('_')
        return load(Path(__file__).parent/'act'/name/('net'+n+'.npz'))
    return control(e,o,old,weights,version)
