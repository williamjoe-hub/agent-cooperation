"""Choose a task, then resolve simultaneous traffic conditional on that task."""
from functools import lru_cache
import numpy as np
from junction30 import Pilot as Planner
from helm30 import paths,FAR,weights
from dynamics import encode

@lru_cache(96)
def degree(k):
    return {c:sum(c+q in k.floor for q in (-k.w,k.w,1,-1)) for c in k.floor}

def gap(w,x,y):
    return abs(x//w-y//w)+abs(x%w-y%w)

class Pilot(Planner):
    def features2(self):
        base,h,cells,query=self.fields()
        k=self.k;w=k.w;mv=k.moves;doors=degree(k)
        s,q=self.p;me=s//4;peer=q//4
        loaded=self.h[1]
        reach=gap(w,me,peer)
        near=mv[q][q%4]//4
        o,_,j,l,g=self.cells[:5]
        ally=paths(k,q)
        if loaded==9:target=g
        elif loaded==1:target=o
        else:
            a,b=self.timer
            target=j if ally[j].d+4*(a>20 if loaded==5 else a<=20)<=ally[l].d+4*(b>20 if loaded==5 else b<=20)else l
        towards=mv[q][ally[target].first]//4
        passages=doors[me];other=doors[peer]
        x=np.empty(1088,'f')
        x[:896]=base
        for a in range(5):
            f=mv[s][a]//4
            d=gap(w,f,peer)
            exits=doors[f]
            j=896+32*a
            x[j:j+32]=(1,a==4,f==peer,f==near,f==towards,f==self.previous[1],f==self.previous[0],a==s%4,
                  d==1,d==2,d>reach,d<reach,gap(w,f,near)==1,gap(w,f,towards)==1,exits==1,exits==2,
                  exits>=3,.5*(exits-passages),f==peer and near==me,f==towards and loaded==9,
                  f==near and self.still[1]>=2,f==near and loaded==5,f==peer and self.blocked>0,f==peer and self.still[1]>1,
                  f==near and loaded==3,f==towards and loaded==3,f==towards and loaded==5,f==towards and other<=2,
                  f==me,f==peer and other==1,a==(q%4^1),a==q%4)
        x[1056:1072]=0.
        if self.option>=0:x[1056+self.option]=1.
        x[1072:]=(self.option>=0,reach==1,reach==2,reach==3,reach==4,.25*passages,.25*other,near==me,towards==me,
                  self.blocked>0,self.still[1]>2,self.h[0]==9,loaded==9,self.still[0]>2,self.stagnant>=3,reach>4)
        return x,h,cells,query,(me,peer,near,towards,reach)

    def priorities(self,option,c,parts):
        me,peer,near,towards,reach=parts
        k=self.k;s=self.p[0];mv=k.moves
        if option==13:return 4
        if option==14:return self.aside()
        if c<0:return 4
        plain=paths(k,s)
        prior=self.steer(c,plain,paths(k,s,peer))
        if prior>=4 or reach>4:return prior
        d=plain.get(c,FAR).d
        if not 1<d<90:return prior
        f=mv[s][prior]//4
        threat=f in (peer,near,towards)or self.blocked>0
        r=None
        for a,u in enumerate(mv[s][:4]):
            if a==prior:continue
            f=u//4
            if f==me or f==peer:continue
            loss=paths(k,u).get(c,FAR).d+1-d
            if loss>0 and (not threat or reach>2 or loss>2):continue
            if r is None:
                r=np.full(6,-100.,'f')
                r[prior]=0.
            r[a]=-.79-.96*loss-.38*(f==near)-.3*(f==self.previous[0])
        if threat and reach<=2 and self.still[0]<2 and self.blocked<2 and self.still[1]<3:
            if r is None:
                r=np.full(6,-100.,'f')
                r[prior]=0.
            r[4]=-2.04-.49*(self.h[0]==9)
        return prior if r is None else r

    def macro(self,params,mix=1):
        k=self.k;s,q=self.p
        if self.option>=0 and gap(k.w,s//4,q//4)>4:
            if self.option==13:return 4
            if self.option==14:return self.aside()
            return self.steer(self.goal,paths(k,s),paths(k,s,q//4))
        x,h,cells,r,parts=self.features2()
        A,a,B,b,C,c=params
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        if self.option<0:
            logits=h+y[:16]+.22*(r@y[32:96])
            best=int(logits.argmax())
            if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
                logits[best]=-100.
                alt=int(logits.argmax())
                if h[alt]>-40:best=alt
            self.option=best;self.goal=cells[best];self.began=self.t
        choices=self.priorities(self.option,self.goal,parts)
        if isinstance(choices,int):return choices
        return int((choices[:5]+y[96:101]+.29*(x[896:1056].reshape(5,32)@y[102:134])).argmax())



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

