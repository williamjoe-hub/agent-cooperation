"""Anticipatory task choices. Allow for the time a partner needs to finish with a pot."""
import numpy as np
from history29 import Room as Tower,Hall as Orbit
from atrium25 import navigate,degree
from option25 import paths,FAR

def limit(d):return max(-1.6,min(1.6,.12*d))
class Advance:
    def features(self,z,t):
        x,h=super().features(z,t)
        k=self.k;i=self.i;j=1-i
        s=z[i];q=z[j];hand=z[2+i];mate=z[2+j]
        stock=dict(z[5])
        busy=sum(v<=20 for v in z[4])
        nclose=z[4].count(21)
        held=sum(h0==3 for h0 in stock.values())
        plates=sum(h0==5 for h0 in stock.values())
        mine=paths(k,s);theirs=paths(k,q)
        h=np.concatenate((h,np.full(6,-80,'f')))
        extra=self.extra=[-1]*6
        f=[]
        if hand==1:
            for n,stations in enumerate((k.onions,k.plates)):
                loc=min(stations,key=lambda c:mine[c].d)
                enabled=(not busy and mate==3 and nclose)if n else(busy==2 and mate==5)
                if enabled and h[2*n]<-.6:
                    extra[2+n]=loc;h[20+n]=-.35-.084*mine[loc].d
        for n,(pot,timer) in enumerate(zip(k.pots,z[4])):
            a=mine[pot].d;b=theirs[pot].d
            wait=(max(timer+1,b)if timer<=20 else b)-a
            if (hand==3 and timer<=20 and mate in (5,1,9)and wait<16)or(hand==5 and timer==21 and mate==3 and wait<14):
                extra[n]=pot
                h[18+n]=.45-.105*a-.138*max(wait,0)-(mate==1)
            best=900;slot=-1
            if hand in (1,3,5):
                for c in sorted(k.counters):
                    if c not in mine:continue
                    if hand==1:
                        w=stock.get(c)
                        if not(w==3 and timer>20 or w==5 and timer<=20):continue
                        price=mine[c].d+paths(k,mine[c].end)[pot].d
                    else:
                        if c in stock or mine[c].d>7:continue
                        price=mine[c].d*3+paths(k,mine[c].end)[pot].d*2+min(14,theirs[c].d)
                    if price<best:best=price;slot=c
            if slot>=0 and not(n and extra[4]==slot)and not any(c==slot and h[d]>-40 for d,c in enumerate(self.target)):
                extra[4+n]=slot;h[22+n]=(.95 if hand==1 else-.79)-.1*mine[slot].d
            for r in (0,1):
                y=z[i^r];g=z[2+(i^r)];other=z[2+(j^r)]
                rides=paths(k,y)
                dist=rides[pot].d
                fa=min(k.onions,key=lambda c:rides[c].d);pl=min(k.plates,key=lambda c:rides[c].d)
                u=rides[fa].d+paths(k,rides[fa].end)[pot].d
                v=rides[pl].d+paths(k,rides[pl].end)[pot].d
                p=z[j^r];d=paths(k,p)[pot].d
                gap=max(d,timer+1) if timer<=20 else d
                block=paths(k,y,p//4).get(pot,FAR).d
                f.extend((limit(u-dist),limit(v-dist),limit(dist-d),limit(gap-dist),
                          limit(gap-u),limit(gap-v),limit(block-dist),block>45,g==3 and timer<=20,
                          g==5 and timer==21,timer==21 and other==3,timer<=20 and other==5,
                          g==1 and other==5 and gap<=u,g==1 and other==3 and timer==21 and d<v,
                          g==1 and timer<=20 and v<=timer+1,g==3 and other==5 and timer<=20 and gap<dist+8,
                          g==5 and other==3 and timer==21 and d<dist+8,gap<dist+3,timer<=20 and t+gap+10>400,t+dist+24>400))
            c=extra[n+4]
            f.extend((min(2.,held*.33),min(1.5,plates*.5),extra[n]>=0,c>=0,mine[c].d*.11 if c>=0 else 0.,
                      theirs[c].d*.11 if c>=0 else 0.,nclose>0 and mate==3,busy==2 and mate==5))
        return np.concatenate((x,np.asarray(f,'f'))),h

    def move(self,z,t):
        if self.pick<18:return super().move(z,t)
        c=self.extra[self.pick-18]
        if c<0:return -1
        s=z[self.i];q=z[1-self.i]
        u=navigate(self.k,s,q,c,self.blocked,self.jam,self.still[1])
        if isinstance(self,Tower)and self.jam and self.still[1]<=3:
            r=paths(self.k,s)[c]
            if r.first<4 and self.k.moves[s][r.first]//4==q//4 and c not in paths(self.k,s,q//4):u=r.first
        return 4 if self.pick<20 and u==5 else u
class Room(Advance,Tower):
    pass
class Hall(Advance,Orbit):
    pass

