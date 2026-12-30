"""Estimate the benefit of changing one move and resuming the current task policy."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from helm30 import Pilot
from dynamics import encode
from rescue27 import send

@lru_cache(8)
def models(keys):
    out=[]
    for tag in keys:
        with np.load(Path(__file__).parent/('talk30_'+tag+'.npz'),allow_pickle=False)as z:
            out.append(tuple(z[k]for k in 'AaBbCc'))
    return out

class Recovery(Pilot):
    last_change=-400
    def consider(self,a,age,mask):
        s,q=self.p
        w=self.k.w
        d=abs(s//4%w-q//4%w)+abs(s//4//w-q//4//w)
        traffic=d<=2 or self.blocked or self.stagnant>=2 or self.dry>23 or a==4
        if mask==1:return traffic
        if mask==2:return traffic or age==0
        if mask==3:return traffic and a!=5
        if mask==4:return age==0 or a==4
        if mask==5:return a!=5
        if mask==6:return self.t>=307 or traffic
        if mask==7:return a==4 or self.k.moves[s][a]//4==q//4 or self.blocked or self.stagnant>1 or self.dry>=30
        return True
    def choose(self,policy,a,opts):
        keys,margin,blend,positive,rest,period,delay,finish,mask,confidence,effort=opts
        if self.t<delay or self.t>=finish or self.t-self.last_change<period:return a
        pick=policy.pick
        if pick<0:return a
        age=self.t-policy.tick
        if not self.consider(a,age,mask):return a
        raw,h,_=self.features()
        x=np.zeros(1056,'f')
        x[:1024]=raw
        x[1024+a]=1;x[1030+pick]=1;x[1054]=min(1.,age*.13);x[1055]=age==0
        mean=np.zeros(6,'f');sq=np.zeros(6,'f')
        for A,b,B,c,C,d in models(keys):
            y=np.tanh(np.tanh(x@A+b)@B+c)@C+d
            p=.68*y[:6]+.13*y[6:12]+.19*y[12:18]
            u=(1-blend)*p+blend*(positive*y[18:24]+y[24:30])
            u=(u-u[a])/6
            mean+=u;sq+=u*u
        mean/=len(keys)
        if confidence:mean-=confidence*np.sqrt(np.maximum(0.,sq/len(keys)-mean*mean))
        if rest:mean[4]-=rest
        mean[h[32:38]<-40]=-100.
        best=int(mean.argmax())
        if best!=a and mean[best]>margin+float(a==5)*effort:
            self.last_change=self.t
            return best
        return a

def select(e,o,old,opts):
    m=e.surface24
    if not hasattr(e,'turnout30'):e.turnout30=Recovery(e.k,e.role)
    p=e.turnout30
    p.observe(encode(e.k,o),int(o['step']))
    a=p.last=int(old(e,o))
    if e.active or getattr(e,'mode25',-1)!=(31 if m==9 else 17):return a
    f=getattr(e,'forecast26',None)
    if f is None or not f.promoted or m==9 and not f.keep:return a
    policy=f.probe if m==9 else f.new
    b=p.choose(policy,a,opts)
    if a!=b:
        p.last=send(e,b);policy.pick=-1
        for label in ('aid27','turns27','order29','pantry27','player29'):
            q=getattr(e,label,None)
            if q is not None:
                if hasattr(q,'w'):q.w.last=b
                else:q.last=b
    return p.last

