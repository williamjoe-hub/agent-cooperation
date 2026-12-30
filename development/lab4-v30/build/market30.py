"""Policy improvement on an interaction decision. All features use the same round."""
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(8)
def critics(keys):
    terms=[]
    for s in keys:
        with np.load(Path(__file__).with_name('market30_'+s+'.npz'),allow_pickle=False)as z:
            terms.append(tuple(z[k]for k in 'AaBbCc'))
    return terms

def revise(a,z,t,x,h,y,hidden,k,config):
    keys,minimum,blend,positive,penalty,period,delay,stop,mode,confidence,gap=config
    if t<delay or t>=stop or t-getattr(a,'amend30',-400)<period:return k
    hand=z[2+a.i]
    trouble=a.tail>1 or a.blocked>0 or a.empty>21
    if mode==1 and not trouble and (k<12 or k>=18):return k
    if mode==2 and not trouble and hand!=1 and t<330:return k
    if mode==3 and not trouble and t<310:return k
    if mode==4 and hand!=1 and not trouble:return k
    if mode==5 and not trouble:return k
    c=len(h)
    good=h>-40.
    if np.count_nonzero(good)<2:return k
    dt=np.maximum(0.,y[k]-y)
    v=np.zeros(1344,'f')
    v[:len(x)]=x
    v[1216:1264]=hidden
    v[1264+k]=1.
    v[1288:1288+c]=good
    v[1312:1312+c]=np.clip((y-y[k])*.19,-1.7,.9)*good
    v[1336:]=(hand==1,hand==3,hand==5,a.tail>1,a.empty>=21,a.blocked>0,t/400.,max(0.,1.-(400-t)/55.))
    v=np.clip(np.rint(v*64),-127,127)*(1./64.)
    avg=np.zeros(c,'f');sq=np.zeros(c,'f')
    for A,b,B,d,C,f in critics(keys):
        r=np.tanh(np.tanh(v@A+b)@B+d)@C+f
        e=(1.-blend)*r[:c]+blend*(positive*r[24:24+c]+r[48:48+c])
        e=(e-e[k])*(1./6.)
        avg+=e;sq+=e*e
    avg/=len(keys)
    if confidence:avg-=confidence*np.sqrt(np.maximum(0.,sq/len(keys)-avg*avg))
    avg-=penalty*dt
    if gap and not trouble:good &= dt<=gap
    if mode==6 and not trouble or mode==7:good[12:18]=False
    if mode==8:good[0]=False;good[2:6]=False
    avg[~good]=-80.
    j=int(avg.argmax())
    if j!=k and avg[j]>minimum:
        a.amend30=t
        return j
    return k

def plan(a,z,t,p,perturb,config):
    u=a.move(z,t)if a.pick>=0 else -1
    if u>=0:return u
    x,h=a.features(z,t)
    b=np.tanh(np.tanh(x@p[0]+p[1])@p[2]+p[3])
    y=(b@p[4]+p[5])[:-1]+h
    k=int(y.argmax())
    if perturb and ((a.tail>=3 and a.tail%4==3)or(a.empty>=28 and a.empty%5==3)or(a.blocked>=7 and t%5==0)):
        y[k]-=100
        if h[int(y.argmax())]>-40:k=int(y.argmax())
    a.pick=revise(a,z,t,x,h,y,b,k,config);a.tick=t
    u=a.move(z,t)
    return u if u>=0 else 4
