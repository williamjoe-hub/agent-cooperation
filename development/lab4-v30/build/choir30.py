"""Conditional task scores based only on the current episode."""
from wake30 import Pilot as Observer,gap,paths,weights,encode
import numpy as np

_M=np.array([[-1,1,-1,-1,1,1,1,-1,1,1,0,0,0],
             [0,0,1,-1,1,-1,0,0,0,0,0,0,0],
             [0,0,0,0,0,0,0,1,1,1,1,1,-.26],
             [-.33,-.33,0,0,0,0,-.33,0,0,0,.4,.4,1]],'f')
def forecast(y):
    a=y[144:157];b=y[164:177]
    p=np.exp(.90*(a-a.max()));q=np.exp(.90*(b-b.max()))
    return _M@(p*(.725/p.sum())+q*(.415/q.sum()))

from transitmap30 import vector
class Pilot(Observer):
    def features2(self):
        x,h,d,r,p=super().features2()
        return np.concatenate((x,vector(self,d,h))),h,d,r,p

    def macro(self,params,mix=1):
        self.option=-1
        x,h,cells,r,parts=self.features2()
        A,a,B,b,C,c=params
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        y[:16]+=forecast(y)@y[192:256].reshape(4,16)
        logits=h+y[:16]+.22*(r@y[32:96])+.31*(x[1408:1664].reshape(16,16)@y[256:272])
        shared=y[96:101]+.29*(x[896:1056].reshape(5,32)@y[102:134])
        score=np.zeros(6,'f')
        w=np.exp(logits-logits.max())
        for j in range(16):
            if h[j]<=-40 or w[j]<1.e-22:continue
            u=self.priorities(j,cells[j],parts)
            if isinstance(u,(int,np.integer)):score[u]+=w[j]
            else:
                d=u[:5]+shared;d=np.where(u[:5]>-40,d,-1000.)
                p=np.exp(d-d.max());score[:5]+=w[j]/p.sum()*p
        s,q=self.p
        imp=.48*y[272:278]
        for j,v in enumerate(self.k.moves[s]):
            if j<4 and self.previous[0]==v//4:
                if self.quiet[0]>1:imp[j]-=.81
                if self.dry>=22 and self.quiet[0]>2:imp[j]-=.98
            if self.blocked>=2 and v//4==q//4:imp[j]-=2.1
            if self.stagnant>=3 and v==s and j!=5:imp[j]-=.81
        if self.h[0]!=5 and self.still[0]>=4:imp[4]-=1.04
        score*=np.exp(imp-imp.max())
        best=int(score.argmax())
        if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
            peak=score.sum()*1.e-8;score[best]=-1.
            alt=int(score.argmax())
            if score[alt]>peak:best=alt
        return best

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

