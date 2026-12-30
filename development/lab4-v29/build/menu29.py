"""Evaluate each option by the board it would leave for both cooks."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from atrium25 import degree,navigate
from option25 import paths,FAR
from route29 import Pilot,values

ROOT=Path(__file__).parent
OPTIONS={}
@lru_cache(8)
def model(name):
    with np.load(ROOT/('menu29_'+name+'.npz'),allow_pickle=False)as z:
        return tuple(z[k]for k in 'AaBbCcDd')
def gap(a):return .11*min(12,max(-12,a))
def dist(a):return .058*min(25,a)
def total(a):return .016*min(a,90)
def one(v,n):return (j==v for j in range(n))
def handclass(h):return (1,3,5,9).index(h)

@lru_cache(8192)
def useful(k,s,p):
    mine=paths(k,s);o=k.onions[0]
    frompot=paths(k,mine[p].end)
    result=[]
    for c in sorted(k.counters):
        if c not in mine or mine[c].d>=7 or frompot[c].d>=21:continue
        if mine[c].end//4==frompot[c].end//4:continue
        cost=mine[c].d+paths(k,mine[c].end)[o].d+frompot[c].d+paths(k,frompot[c].end)[p].d
        saving=mine[p].d+frompot[o].d-cost
        if saving>1:result.append((c,saving))
    return tuple(sorted(result,key=lambda e:-e[1]))

class Scored(Pilot):
    def move(self,z,t):
        if self.pick<18:return super().move(z,t)
        c=self.plus[self.pick-18]
        if c<0:return -1
        a=navigate(self.k,z[self.i],z[1-self.i],c,self.blocked,self.jam,self.still[1])
        return 4 if a==5 and self.pick<20 else a
    def options(self,z,t,teacher,view):
        x,bias=self.features(z,t)
        h=np.full(22,-80.,'f')
        y=values(self.k,x,bias,teacher,view)
        ok=bias>-40
        h[:18]=np.where(ok,np.maximum(-14.,y-y[ok].max()),-80.)
        i=self.i;k=self.k
        s,q,w,mate=z[i],z[1-i],z[2+i],z[3-i]
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        mine=paths(k,s);other=paths(k,q);block=paths(k,s,q//4)
        self.plus=[-1]*4
        stock=dict(z[5]);count=sum(v==3 for v in stock.values());need=sum(max(0,v-20)for v in z[4])
        for j,(p,timer)in enumerate(zip(k.pots,z[4])):
            dt=mine[p].d;dq=other[p].d
            filling=w==3 and timer<=20 and mate==5
            ready=w==5 and timer==21 and mate==3
            lag=(max(timer+1,dq)if filling else dq)-dt
            if (filling or ready)and lag<=9:
                self.plus[j]=p;h[18+j]=-1.4-.28*max(lag,0)-.057*dt
            if w!=3 or timer<=21 or count+1>=need or t>356:continue
            for slot,gain in useful(k,s,p):
                if slot in stock:continue
                same=-1
                for a in range(6,11):
                    if self.target[a]==slot and h[a]>-40:same=a
                if j and self.plus[2]==slot:same=20
                bonus=-3.+.18*min(12,gain)
                if same>=0:h[same]=max(h[same],bonus)
                else:self.plus[2+j]=slot;h[20+j]=bonus
                break
        low=min(z[4]);left=400-t
        options=np.zeros((22,144),'f')
        prev=self.pick;tick=self.tick
        self.tick=t
        for a in range(22):
            if h[a]<-40:continue
            u=[]
            c=self.target[a]if a<12 and a!=1 else self.plus[a-18]if a>=18 else -1
            shelf=c in k.counters
            kind=0 if a==0 else 1 if a==2 else 2 if a==5 else (3 if w==1 else 4)if shelf else (5 if w==3 else 6)if c>=0 else 7 if a==1 else 8 if a==13 else 9
            self.pick=a
            first=self.move(z,t)
            if first<0:first=4
            pos=mine[c].end if c>=0 else k.moves[s][first]
            dt=mine[c].d if c>=0 else 1
            dq=other[c].d if c>=0 else 0
            step=k.moves[s][first]//4
            after=w
            if c>=0:
                if shelf:after=stock.get(c,0)if w==1 else 1
                else:after=3 if a==0 else 5 if a==2 else 9 if w==5 else 1
            u.extend(one(kind,10))
            for item in (w,mate,after):u.extend(one(handclass(item),4))
            u.extend((a>=18,a>=20,a==11,a==10,max(-2.,float(h[a])*.22),h[a]>-.20,h[a]>-1.2,
                first==5,first==4,step==s//4,step==q//4,step==k.moves[q][q%4]//4,step==self.before[0],step==self.before[1],
                degree(k,step)*.25,degree(k,pos//4)*.25,dist(dt),dist(dq),gap(dt-dq),gap(block.get(c,FAR).d-dt if c>=0 else 0),
                c>=0 and block.get(c,FAR).d>45,dt<=2,dt<=4,total(left-dt),need/6.,count*.25,low<=20,low<=6))
            post=paths(k,pos)
            for loc in o,b,g:
                u.extend((dist(post[loc].d),gap(mine[loc].d-post[loc].d),gap(dt+post[loc].d-other[loc].d)))
            m0,m1=k.pots
            firstPot=int(c==m1 or c!=m0 and post[m1].d<post[m0].d)
            for j in (firstPot,1-firstPot):
                p=k.pots[j];tv=z[4][j]
                side=paths(k,post[p].end)
                f=post[o].d+paths(k,post[o].end)[p].d
                dish0=post[b].d+paths(k,post[b].end)[p].d
                mf=other[o].d+paths(k,other[o].end)[p].d
                mb=other[b].d+paths(k,other[b].end)[p].d
                loop=side[o].d+paths(k,side[o].end)[p].d
                service=side[b].d+paths(k,side[b].end)[p].d
                goal=side[g].d
                food=post[p].d if after==3 else f+(0 if after==1 else post[g].d if after==9 else 3)
                dish=post[p].d if after==5 else dish0+(0 if after==1 else 3)
                feed=other[p].d if mate==3 else mf+(0 if mate==1 else other[g].d if mate==9 else 3)
                plate=other[p].d if mate==5 else mb+(0 if mate==1 else 3)
                u.extend((c==p,tv<=20,tv==21,tv==22,tv==23,tv<=6,.05*min(tv,20),gap(max(0,tv-dt)),gap(tv-other[p].d),
                    dist(post[p].d),dist(other[p].d),gap(dt+post[p].d-mine[p].d),gap(dt+post[p].d-other[p].d),gap(dt+post[p].d-tv),
                    dist(f),dist(dish0),dist(loop),dist(service),dist(goal),gap(dt+food-feed),gap(dt+dish-plate),other[p].d<=4,other[p].d<=8))
                lag=dt;nxt=tv;bonus=0
                if c==p:
                    if tv<=20 and w==5:lag=max(dt,tv+1);nxt=23;bonus=1
                    if tv>20 and w==3:nxt=20 if tv==21 else tv-1
                    if tv<=20 and w==3:lag=max(dt,max(tv+1,other[p].d)+1);nxt=22
                    if tv==21 and w==5:lag=max(dt,other[p].d+20);nxt=23;bonus=1
                need2=max(0,nxt-20);due=(lag+20 if tv>20 else tv+1)if nxt<=20 else 0
                solo=lag+food+(need2-1)*loop+max(20,service)+goal if need2 else max(lag+dish,due)+goal
                pair=own=supply=999
                for n in range(need2+1):
                    aa=lag+food+(n-1)*loop if n else 0
                    bb=feed+(need2-n-1)*loop if need2-n else 0
                    hot=max(aa,bb)+20 if need2 else due
                    home=max(hot,aa+service if n else lag+dish)+goal
                    away=max(hot,bb+service if need2-n else plate)+goal
                    pair=min(pair,home,away);own=min(own,home)
                    if n:supply=min(supply,away)
                u.extend((total(solo),total(pair),gap(left-solo),gap(left-pair),gap(own-pair),gap(supply-pair),left>=pair,left>=solo,left>=pair+8,left>=solo+8,
                          bonus,mate==5 and tv<=20 and other[p].d+1<=tv,mate==3 and tv==21 and other[p].d<=dt+2))
                if shelf:
                    front=paths(k,side[c].end)[p].d+side[c].d
                    u.extend((gap(loop-front),gap(mine[p].d+side[o].d-(dt+post[o].d+front)),gap(feed-(other[c].d+paths(k,other[c].end)[p].d)),side[c].end//4!=pos//4))
                else:u.extend((0,0,0,0))
            options[a,:len(u)]=u
        self.tick=tick;self.pick=prev
        return x,h,options

def score(x,h,options,p,mul):
    A,a,B,b,C,c,D,d=p
    g=np.tanh(x@A+a)
    ids=h>-40
    u=np.tanh((options[ids]@B+b)+g)
    v=np.tanh(u@C+c)
    y=h.copy();y[ids]+=mul*(v@D+d).ravel()
    return y
def act(a,z,t,teacher,view,spec):
    move=a.move(z,t) if a.pick>=0 else -1
    if move>=0:return move
    tag,mul,delta=spec
    x,h,f=a.options(z,t,teacher,view)
    y=score(x,h,f,model(tag),mul)
    k=int(y.argmax());base=int(h[:18].argmax())
    if y[k]<y[base]+delta:k=base
    a.pick=k;a.tick=t
    u=a.move(z,t)
    return u if u>=0 else 4

