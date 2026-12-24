"""Role estimates across multiple interactions, using relative velocities and distances."""
import numpy as np
from event16 import Record
from chef14 import static
from chef15 import features as inputs
from switch14 import actor
class Evidence(Record):
    def __init__(self):
        super().__init__()
        self.rates=[0.]*10
        self.intent=[0.]*10
        self.motion=[0.]*6
        self.overdue=self.since16=0
    def update(self,k,z,i):
        old=self.old
        super().update(k,z,i)
        if old is None:return
        q,u=old[1-i],z[1-i]
        x,y=old[3-i],z[3-i]
        self.since16=0 if x!=y and x!=1 and old[5]==z[5] else self.since16+1
        same=q//4==u//4
        change=x!=y
        self.overdue=self.overdue+1 if min(z[4])==0 else 0
        signals=(same,change,x==1 and y==3,x==1 and y==5,x==3 and y==1 and old[5]==z[5],x==5 and y==9,x==9 and y==1,change and old[5]!=z[5],self.clash>0,self.freeze==0)
        self.rates=[.975*a+b for a,b in zip(self.rates,signals)]
        b=5 if change else 4 if u==q else u%4
        self.motion=[.7*a+(j==b)for j,a in enumerate(self.motion)]
        if change:self.intent=[0.]*10
        else:
            keys=static(k,q)[:3]+(k.pots[0],k.pots[-1])
            for j,f in enumerate(keys):
                self.intent[j]=.6*self.intent[j]+(1 if k.dist[f][q]>k.dist[f][u] else 0 if same else -1)
                self.intent[5+j]=.65*self.intent[5+j]+(k.first[f][q]==b)
def features(k,z,i,r,t):
    a,b=inputs(k,z,i,r,t)
    s,q=z[i],z[1-i]
    X=[v*(.05 if l==0 else .15 if l in (1,9) else .3) for l,v in enumerate(r.rates)]
    X.extend(.3*v for v in r.motion)
    X.extend(.35*v for v in r.intent)
    X.extend(min(32,v)*.03125 for v in (r.quiet,r.since16,r.overdue,r.clash))
    X.extend((r.idle>=6,r.held>=14,r.since16>=32,r.clash>0))
    for f in static(k,q)[:3]+(k.pots[0],k.pots[-1]):
        m=k.first[f][q];to=k.moves[q][m]//4
        X.extend((to==s//4,m==5))
        X.extend(w//4==to for w in k.moves[s][:4])
    return np.concatenate((a,np.asarray(X,'f'))),b
def weights(w):
    if w.shape==(13456,):
        import event16
        return event16.weights(w)
    assert w.shape==(21128,)
    a,b,c,d,e,f=np.split(w,(16384,16448,20544,20608,21120))
    return a.reshape(256,64),b,c.reshape(64,64),d,e.reshape(64,8),f

def policy(r,k,z,i,t,nets,m,e):
    x,b=features(k,z,i,r,t)
    if m==20:v=actor(x,nets[0])
    elif m==21:v=actor(x,nets[1])
    elif m==22:v=.5*(actor(x,nets[0])+actor(x,nets[1]))
    else:
        from chef14 import features as previous
        u,_=previous(k,z,i,r,t)
        opt,old=e.models14
        prior=actor(u,old[1])
        if opt in (10,12) and not (r.held>=17 or r.pause>=42 or r.n>=50 and r.items<r.n*.09):
            prior=.65*actor(u,old[0])+.35*prior
        if opt==13:prior=.5*actor(u,old[0])+.5*prior
        if e.opt15 is not None:
            leg=actor(x[:192],e.opt15[1])
            prior=leg if e.opt15[0]==11 else .5*prior+.5*leg
        alpha={23:.55,24:.72,25:.35,26:.5,27:.65,28:.4,29:.4}[m]
        est=actor(x,nets[0])
        if m in (24,25,28,29):est=.5*(est+actor(x,nets[1]))
        v=(1-alpha)*prior+alpha*est
    v+=b
    if r.repeat>=2 and not(z[2+i]==5 and 0<min(z[4])<20 and r.freeze<22):
        if v.argmax()==r.last:v[r.last]-=min(13,2.4*r.repeat)
    return int(v.argmax())


