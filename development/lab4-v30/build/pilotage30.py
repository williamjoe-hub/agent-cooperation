"""Episode-local decision to switch production plans, trained against actual incumbent trajectories."""
import numpy as np
from dynamics import encode
from track25 import Track
from vendor30 import describe,predict,model
from helm30 import weights
from transit30 import Pilot

def describe_path(h,t,role,width,mode,action):
    q=describe(h,t,role,width)
    x=h[:,:t+1,:6]
    v=[q]
    # Which duty has the incumbent assumed? These are its own decisions at the
    # current time. No action made by the teammate at time t has been observed.
    v.append(np.stack([*(mode==j for j in (-1,0,5,14,17,31,32)),*(action==j for j in range(6))],1))
    a=x[:,:,0]//4;b=x[:,:,1]//4
    d=np.abs(a%width-b%width)+np.abs(a//width-b//width)
    p=x[:,:-1,1];w=np.diff(x[:,:,1],axis=1);z=(w==0)&(np.diff(x[:,:,3],axis=1)==0)
    blocked=(p//4+np.take(np.array([-width,width,1,-1]),p%4)==a[:,:-1])
    for span in (t,min(t,12)):
        features=[]
        for u in (1,0):
            poses=x[:,-span-1:,u]
            use=x[:,-span-1:,u+2]
            turns=(poses[:,:-1]//4==poses[:,1:]//4)
            front=poses[:,:-1]//4+np.take(np.array([-width,width,1,-1]),poses[:,:-1]%4)
            changes=(use[:,:-1]!=use[:,1:])
            same=(poses[:,1:]%4==poses[:,:-1]%4)
            features.extend([(turns&same&~changes).mean(1),(~turns&same).mean(1),(turns&~same).mean(1),
                ((poses[:,2:]//4==poses[:,:-2]//4)&~turns[:,1:]).mean(1),np.mean(changes,1),
                np.mean((use[:,1:]==3)&changes,1),np.mean((use[:,1:]==5)&changes,1)])
            for cell in (9,61,6,32,17,12,21,30,39):
                features.extend([np.mean(front==cell,1),np.any((front==cell)&changes,1)])
            for cx in (1,2,4,5,6,7):features.append(np.mean(poses[:,1:]//4%width==cx,1))
            for cy in (1,3,5):features.append(np.mean(poses[:,1:]//4//width==cy,1))
        features.extend([(z&blocked)[:,-span:].mean(1),(z&~blocked)[:,-span:].mean(1),
            (d[:,-span:]<=1).mean(1),(d[:,-span:]>=5).mean(1)])
        v.append(np.stack(features,axis=1))
    return np.concatenate(v,axis=1).astype('f')

def dispatch(values,n,conf,margin):
    pred=values[:,:,:n]
    score=pred.mean(0)-conf*pred.std(0)
    winner=score.argmax(1)
    return np.where(score.max(1)>margin,winner,-1)
class Officer:
    def __init__(self,e,config):
        self.route,self.ticks,self.conf,self.cut,self.names=config
        self.watch=Track();self.history=[];self.model=None
        self.driver=None;self.choice=None;self.closed=False;self.previous=4
    def call(self,e,o,old):
        if self.closed:return old(e,o)
        z=encode(e.k,o);t=int(o['step']);i=e.role
        if self.driver is None:
            self.history.append((z,self.previous))
            self.watch.observe(e.k,z,i,t)
            raw=self.watch.last=self.previous=int(old(e,o))
            if t>self.ticks[-1]:
                self.closed=True;self.history.clear()
                return raw
            if e.active or t not in self.ticks:return raw
            w=self.watch
            if w.strong(7)or min(w.bad)<max(3,.102*t)or max(w.ll)>-.39*t-1:return raw
            mode=getattr(e,'mode26',getattr(e,'mode25',-1))
            h=np.array([[(r[i],r[i^1],r[2+i],r[3-i],*r[4])for r,u in self.history]],'i')
            f=describe_path(h,t,np.array([i]),e.k.w,np.array([mode]),np.array([raw]))
            j=int(dispatch(predict(f,model(self.route)),len(self.names),self.conf,self.cut)[0])
            if j<0:return raw
            self.driver=Pilot(e.k,i)
            self.model=weights(self.names[j])
            self.choice=(t,j)
            for tick,(z,u)in enumerate(self.history):
                self.driver.last=u
                self.driver.observe(z,tick)
            self.history.clear()
        else:
            self.driver.last=self.previous
            self.driver.observe(z,t)
        self.previous=int(self.driver.macro(self.model,1))
        return self.previous
def act(e,o,old,config):
    if not hasattr(e,'officer30'):e.officer30=Officer(e,config)
    return e.officer30.call(e,o,old)

