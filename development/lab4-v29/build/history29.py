"""Per-episode task reliability estimates for a teammate of unknown style."""
import numpy as np
from lens27 import Tower, Orbit

class Summary:
    def __init__(self,k,z,i,m):
        super().__init__(k,z,i,m)
        self.freq=np.zeros((4,12),dtype=np.float32)
        self.recent=np.zeros((4,12),dtype=np.float32)
        self.latest=np.zeros(4,dtype=np.int32)
        self.visits29=np.zeros((2,2,4),dtype=np.float32)
        self.back=-1

    def note(self,z,a,t):
        x=self.prev
        super().note(z,a,t)
        k=self.k
        i=self.i
        j=1-i
        h=x[2+j]
        cls=0 if h==1 else 1 if h==3 else 2 if h==5 else 3
        u=x[j]
        p=u//4
        v=z[j]
        q=x[i]//4
        moved=p!=v//4
        near=abs(p%k.w-q%k.w)+abs(p//k.w-q//k.w)<3
        offsets=(-k.w,k.w,1,-1)
        cell=p+offsets[u%4]
        changed=h!=z[2+j]
        code=0 if not changed else 1 if cell in k.counters else 2 if cell in k.pots else 3
        events=(1,moved,moved and v//4==self.back,near,u==v and not changed,changed,code==1,code==2,
                code==3,max(x[4])>20,min(x[4])<=20,x[2+i]==h)
        self.freq[cls]+=events
        self.recent*=np.float32(.981)
        self.recent[cls]+=events
        if moved:self.back=p
        if changed:self.latest[cls]=t
        for side,actor in enumerate((i,j)):
            item=x[2+actor]
            if item==z[2+actor]:continue
            at=x[actor]//4+offsets[x[actor]%4]
            if at in k.pots:
                self.visits29[side,k.pots.index(at),int(item==5)]+=1
            if at in k.counters:
                self.visits29[side,int(item==1),2+int(item==5 or z[2+actor]==5)]+=1

    def features(self,z,t):
        base,hint=super().features(z,t)
        a=self.freq
        b=self.recent
        c=a[:,0]
        f=np.empty(128,'f')
        y=f[:96].reshape(4,12,2)
        y[:,:,0]=a*WEIGHT/(a[:,0:1]+10)
        y[:,:,1]=b*WEIGHT/(b[:,0:1]+6)
        y[:,0,0]=a[:,0]*np.float32(1.6)/(t+10)
        y[:,0,1]=b[:,0]*np.float32(1.6)/56
        np.minimum(y,2,out=y)
        m=f[96:112].reshape(4,4)
        m[:,0]=self.latest==0
        m[:,1]=np.minimum(1.,(t-self.latest)*.0125)
        m[:,2]=(c>=24)&(a[:,5]==0)
        m[:,3]=(c>=16)&(3*a[:,1]<c)
        f[112:]=np.minimum(1.7,self.visits29.ravel()*44/(t+31))
        return np.concatenate((base,f)),hint

WEIGHT=np.array([1.6,1.6,5.5,1.6,1.6,5.5,5.5,5.5,5.5,1.6,1.6,1.6],'f')
class Room(Summary,Tower):
    pass
class Hall(Summary,Orbit):
    pass

