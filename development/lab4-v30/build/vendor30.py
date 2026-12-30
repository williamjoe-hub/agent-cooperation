"""Episode-local, observation-only estimation of the value of changing roles."""
from pathlib import Path
from functools import lru_cache
import numpy as np

def norm(v,a):
    return np.minimum(v/a,2.)
def describe(raw,t,role,width):
    # raw has actor-relative pose, hand and pot columns. Only entries 0..t
    # are used. No assumed knowledge of any action attempted by the partner.
    x=np.asarray(raw[:,:t+1,:6],np.int32)
    f=[role*1.,np.full(len(x),t/100.)]
    turn=np.arange(t)
    for j in (1,0):
        s=x[:,:,j]//4
        h=x[:,:,j+2]
        a=s[:,-1];b=s[:,0]
        rolled=x[:,:,j]
        col=s%width;row=s//width
        f.extend([a%width/width,a//width/width,b%width/width,b//width/width,*[h[:,-1]==v for v in (1,3,5,9)]])
        moved=np.diff(s)
        changed=np.diff(rolled)
        events=np.diff(h)
        idle=(changed==0)&(events==0)
        active=events!=0
        source=h[:,:-1];target=h[:,1:]
        f.extend([norm(t-(np.where(active,turn,-1)).max(1),28),
            norm(t-(np.where(moved!=0,turn,-1)).max(1),12)])
        for window in (t,min(28,t)):
            z=s[:,-window:]
            f.extend([norm(col[:,-window:].mean(1),5),norm(row[:,-window:].mean(1),5),
                norm(np.ptp(col[:,-window:],axis=1),6),norm(np.ptp(row[:,-window:],axis=1),6)])
            for item in (idle, (moved==0)&(changed!=0),active,source==3,source==5,source==9,
                (source==1)&(target==3),(source==3)&(target==1),(source==1)&(target==5),
                (source==5)&(target==9),(source==9)&(target==1),col[:,1:]<=2,col[:,1:]==4,
                col[:,1:]>=6,row[:,1:]<=2,row[:,1:]>=5):
                f.append(item[:,-window:].mean(1))
            for lag in (1,2,4,6,10,14):
                f.append((z[:,:-lag]==z[:,lag:]).mean(1))
            f.extend([(z[:,1:]-z[:,:-1]==d).mean(1)for d in (1,-1,width,-width)])
        for n in (3,5,9):
            picks=active&(target==n)
            ends=active&(source==n)
            for ev in (picks,ends):
                count=ev.sum(1)
                f.extend([np.minimum(count,8)*.125,norm((ev*col[:,1:]).sum(1)/np.maximum(1,count),6),
                          norm((ev*row[:,1:]).sum(1)/np.maximum(1,count),6)])
    for j in (4,5):
        clock=x[:,:,j];v=clock[:,-1]
        f.extend([np.mean(clock==23,1),np.mean(clock<=20,1),np.mean(clock==0,1),v/23.,v==23,v==22,v==21,v==0,
                   np.mean((clock[:,1:]<clock[:,:-1])&(clock[:,:-1]>20),1)])
    a=x[:,:,0]//4;b=x[:,:,1]//4
    d=np.abs(a%width-b%width)+np.abs(a//width-b//width)
    f.extend([d[:,-1]/10.,d.mean(1)/10.,(d<=1).mean(1),(d<=2).mean(1),
              np.mean(x[:,:,2]==x[:,:,3],1),np.mean((x[:,:,2]!=1)&(x[:,:,3]!=1),1)])
    return np.stack(f,axis=1).astype('f')
@lru_cache(8)
def model(name):
    with np.load(Path(__file__).with_name('vendor30_'+name+'.npz'),allow_pickle=False)as z:
        return {k:z[k]for k in z.files}
def predict(x,w):
    t=np.clip((x-w['mu'])*w['scale'],-4.,4.)
    z=np.broadcast_to(t,(len(w['A']),)+t.shape)
    h=np.tanh(z@w['A']+w['a'])
    u=np.tanh(h@w['B']+w['b'])
    values= u@w['C']+w['c']
    return values

