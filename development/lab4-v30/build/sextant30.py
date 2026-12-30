"""React to a distribution of simultaneous moves. Inference uses this game only."""
from helm30 import Pilot as Control,paths,encode,weights
import numpy as np
from functools import lru_cache

@lru_cache(1)
def risk_table():
    return np.array([[(v>>b)&1 for b in range(6)]for v in range(64)],'f')
def possible(self,j,s):
    q=self.p[1-j]
    c=s//4+self.dirs[s%4];d=q//4+self.dirs[q%4]
    key=self.kind[c];u=self.h[j];v=self.h[1-j]
    second=j^self.i
    if key in (1,2):return u==1
    if key in (3,4):
        t=self.timer[key-3]
        return u==3 and t>20 or u==5 and not t or second and u==3 and not t and v==5 and d==c
    if key==5:return u==9
    if key==6:return (u==1)==(c in self.stock)or second and c==d and (u==1)!=(v==1)
    return False

class Rider(Control):
    def fields(self):
        data,hints,dest=self.features(False)
        x=np.zeros(1024,'f');x[:640]=data
        h=np.zeros(16,'f')
        k=self.k;w=k.w;mv=k.moves
        far={c:float(v)for c,v in enumerate(hints)}
        nearest=tuple((c,z,0 if z==3 else 1 if z==5 else 2 if z==9 else 3,far[j])
                      for j,c in enumerate(dest) if j>=5 and c>=0 for z in [self.stock.get(c,0)])
        for r in (0,1):
            a0,b0=self.p[r],self.p[1-r];a,b=a0//4,b0//4;hand=self.h[r]
            first,other=paths(k,a0),paths(k,b0)
            candidates=[v//4 for v in mv[b0]]
            for u,ns in enumerate(mv[a0]):
                v=ns//4;valid=possible(self,r,ns)
                legal=(ns!=a0 and (a!=v or valid)) if u<4 else u==4 or valid
                risk=sum(1<<j for j,f in enumerate(candidates)if v==f or v==b and f==a)
                md=abs(v%w-b%w)+abs(v//w-b//w)
                start=640+(r*6+u)*32
                z=x[start:start+32]
                z[:12]=(legal,valid,a!=v,ns%4==a0%4,v==b,v==self.previous[r],v==self.previous[1-r],
                    v==candidates[b0%4],md==1,md==2,min(1.5,md*.082),self.deg[v]*.25)
                point=v+self.dirs[ns%4];touch=u==5
                nxt=paths(k,ns);prior=-1.8
                for j,c in enumerate(dest[:5]):
                    d=0 if touch and point==c else nxt[c].d
                    diff=first[c].d-d
                    z[12+j]=max(-1,min(1,diff))
                    z[17+j]=max(-1.6,min(1.6,(d-other[c].d)*.13))
                    if diff>0 and not r and far[j]>-40:prior=max(prior,.43*far[j])
                counter=False
                for c,what,j,m in nearest:
                    d=0 if touch and point==c else nxt[c].d
                    if d<first[c].d:
                        z[22+j]=1
                        if not r and m>-40:prior=max(prior,.4*m-.6)
                    counter|=c==point
                z[26:]=(self.kind[point]==6,counter,point in self.stock,point==b+self.dirs[b0%4],risk!=0,touch and valid)
                if not r:
                    if u<4:prior=max(-.95,prior)-.28*(v==b)-.22*(self.previous[0]==v)
                    elif u==4:prior=0 if hand==5 and min(self.timer)<7 else -1.4
                    elif self.kind[point]==6:prior=max(-1.2,prior)+.34
                    elif hand==9:prior=4.1
                    else:prior=max(prior,.23)+(.40 if hand==1 else 1.72)
                    h[u]=prior if legal else -80.;h[u+6]=risk
        h[12:]=(self.stagnant,self.dry,self.blocked,1.72 if self.h[1]==9 else .72 if self.h[0]==9 else 1.22)
        return x,h
    def macro(self,p,mix=1):
        x,h=self.fields()
        A,a,B,b,C,c=p
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        pred=y[6:12]
        prob=np.exp(pred-pred.max());prob/=prob.sum()
        op=.82*y[28:64].reshape(6,6).T-h[15]*risk_table()[h[6:12].astype('i')]
        score=y[:6]+h[:6]+op@prob
        code=int(score.argmax())
        if mix and self.stagnant>=3 and self.stagnant%3==0:
            score[code]=-99.
            code=int(score.argmax())
        return code
Pilot=Rider


def apply_trip(e,o,old,m,cfg):
    if not hasattr(e,'journey29'):
        from profile29 import Switch
        e.journey29=Switch(e,encode(e.k,o),(cfg[0],1,cfg[2]))
        e.journey29.actor=Pilot(e.k,e.role)
    trip=e.journey29
    if trip.closed:return old(e,o)
    z=encode(e.k,o);t=int(o['step']);a=trip.actor
    a.last=trip.last;a.observe(z,t)
    if trip.at<0:
        trip.w.observe(e.k,z,e.role,t)
        trip.p.watch(e.k,z,e.role,t,trip.w,e.root24/'coast26_moves.npz')
        if not e.active and t in (9,11,14,21,29,41,53,68,86,108) and trip.willing(e.k,e.role,z,t,m,e.root24):
            trip.at=t
            trip.policy=weights(cfg[0])
        else:
            if t>=108:trip.closed=True
            trip.last=trip.w.last=int(old(e,o))
            return trip.last
    trip.last=a.macro(trip.policy,cfg[1])
    return trip.last

