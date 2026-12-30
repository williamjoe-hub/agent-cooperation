"""Forecast two skill choices, and recheck the second when it becomes executable."""
from pathlib import Path
from functools import lru_cache
import numpy as np

@lru_cache(5)
def models(keys):
    batch=[]
    for key in keys:
        with np.load(Path(__file__).with_name('splice30_'+key+'.npz'),allow_pickle=False)as archive:
            batch.append(tuple(archive[k]for k in 'AaBbCc'))
    return batch
def inputs(a,z,t,x,h,y,b,k,order):
    v=np.zeros(1664,'f')
    v[:len(x)]=x
    v[1216:1264]=b
    v[1264+k]=1.
    good=h>-40.
    v[1288:1288+len(h)]=good
    v[1312:1312+len(h)]=np.clip((y-y[k])*.19,-1.7,.9)*good
    hand=z[2+a.i]
    v[1336:1344]=(hand==1,hand==3,hand==5,a.tail>1,a.empty>21,a.blocked>0,t/400.,max(0.,1.-(400-t)/55.))
    for j,r in enumerate(order):
        pos=1344+32*j
        v[pos+r]=1
        delta=y[k]-y[r]
        v[pos+24:pos+26]=(delta*.08,delta*.30)
        for u in range(6):v[pos+26+u]=delta<.5*(1<<u)
    for c in range(2):
        j=c^a.i
        v[1440+c*81+z[j]//4]=1
        v[1602+c*24+z[4][c]]=1
        v[1650+c*4+min(3,z[2+j]>>1)]=1
    v[1658+a.i]=1.
    for l in range(4):v[1660+l]=400-t<=(l+1)*25
    return np.clip(np.rint(v*64),-127,127)*(1./64.)

def revise(a,z,t,x,h,y,b,k,cfg):
    keys,margin,gap,mode,cooldown,until,cost,discount,confidence=cfg
    last=getattr(a,'change30',-400)
    expect=getattr(a,'after30',None)
    if expect is None:
        if t-last<cooldown or t>=until or t<12:return k
        if mode==3 and a.tail<=1 and a.empty<=21 and a.blocked==0 and t<324:return k
    order=[k]
    for j in range(1,3):
        q=-1
        for index in range(len(h)):
            if h[index]>-40 and index not in order and (q<0 or y[index]>y[q]):q=index
        if q<0:break
        order.append(q)
    if expect is not None:
        a.after30=None
        j,fav=expect
        if j<len(order)and t-last<=24 and (fav<0 or k==fav)and y[k]-y[order[j]]<9.:return order[j]
        return k
    if len(order)<2:return k
    values=np.zeros(128,'f')
    v=inputs(a,z,t,x,h,y,b,k,order)
    layers=models(keys)
    for A,r,B,s,C,w in layers:
        values+=np.tanh(np.tanh(v@A+r)@B+s)@C+w
    values*=1./len(layers)
    score=(.62*values[:9]+.38*(values[9:18]+values[18:27]))*(1./6.)
    best=margin;action=0
    for j in range(1,3*len(order)):
        if mode==1 and j%3 or mode==2 and j<3:continue
        penalty=gap*max(y[k]-y[order[j//3]],0.)
        value=score[j]-score[0]-penalty
        if j%3:
            follow=score[j//3*3]+values[27+j]/6.-score[0]-penalty
            value+=discount*(follow-value)-cost
        if value>best:best=value;action=j
    if not action:return k
    a.change30=t
    if action%3:
        start=54+24*(action//3)
        q=values[start:start+24]
        task=int(q.argmax())
        if 1./np.exp(q-q[task]).sum()<confidence:return k
        a.after30=(action%3,task if confidence>=0 else -1)
    return order[action//3]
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

