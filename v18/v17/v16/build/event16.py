"""Task policy trained on variable-length transitions between kitchen interactions."""
import numpy as np
from switch14 import Match
from chef14 import static
class Record(Match):
    def __init__(self):
        super().__init__()
        self.runs=self.fills=self.dishes=0.
        self.clash=0
        self.goal=None
        self.cut=self.jobs=self.repeatjob=0
        self.prevjob=None
    def update(self,k,z,i):
        o=self.old
        super().update(k,z,i)
        if o is None:return
        self.runs=.98*self.runs+(self.held==0)
        self.dishes=.987*self.dishes+(o[3-i]==5 and z[3-i]==9)
        self.fills=.987*self.fills+(o[3-i]==3 and z[3-i]==1 and o[5]==z[5])
        self.clash=self.clash+1 if k.moves[o[i]][self.last]!=z[i] else 0
        if self.goal is not None:
            f=self.goal
            if (not self.freeze or not self.held or o[5]!=z[5] or self.clash or self.last==5 or
                self.duration>=7 or any((a>20 or b==0) and a!=b for a,b in zip(o[4],z[4])) or
                k.moves[z[i]][k.first[f][z[i]]]//4==z[1-i]//4):
                self.goal=None
def weights(w):
    assert w.shape==(13456,)
    a,b,c,d,e,f=np.split(w,(8192,8256,12352,12416,13440))
    return a.reshape(128,64),b,c.reshape(64,64),d,e.reshape(64,16),f
def score(x,model):
    a,b,c,d,e,f=model
    return (np.maximum(np.maximum(x@a+b,0)@c+d,0)@e+f)[:9]
def features(k,z,i,r,t):
    s,q,h,y=z[i],z[1-i],z[2+i],z[3-i]
    ts,it=z[4],dict(z[5])
    p=ts[0];v=ts[1] if len(ts)==2 else 24
    need=sum(max(u-20,0) for u in ts)
    busy=sum(u<=20 for u in ts);lo=min(ts)
    a,b,g,_,shelves=static(k,s)
    c=d=e=m=-1
    dist=k.dist
    on=pl=0
    for f in it:
        if it[f]==3:
            on+=1
            if c<0 or dist[f][s]<dist[c][s]:c=f
        elif it[f]==5:
            pl+=1
            if d<0 or dist[f][s]<dist[d][s]:d=f
    if h in (3,5):
        e=next((f for f in shelves if f not in it),-1)
        from chef15 import links
        price=9999
        for f in links(k):
            if f in it:continue
            ds,dq=dist[f][s],dist[f][q]
            for po,u in zip(k.pots,ts):
                if (u>20)!=(h==3):continue
                val=3*max(ds,dq)+3*ds+5*k.link[f,po]+((u-21)*4 if h==3 else 0)
                if val<price:m=f;price=val
    X=[u==w for u in (h,y) for w in (1,3,5,9)]
    X.extend((i,k.ring,len(ts)==1,need/6,busy*.5,on*.5,pl*.5,t>=370))
    def norm(u):return min(u,16)*.0625
    for f,u in ((k.pots[0],p),(k.pots[-1],v)):
        ds,dq=dist[f][s],dist[f][q]
        X.extend((u==0,u==21,u==22,u==23,u==24,u<=20,min(20,u)*.05,u<=6))
        X.extend((norm(ds),norm(dq),ds<dq,ds==dq,norm(k.link[a,f]),norm(k.link[b,f]),
                  norm(min(k.link[f,o] for o in k.goals)),norm(int(k.pot_cost[f])),u<=ds,
                  u<=dist[b][s]+k.link[b,f],u<=dist[b][q]+k.link[b,f],norm(dist[a][s]+k.link[a,f])))
    moves=k.moves[s]
    for f in (a,b,g,c,d,e,m,k.pots[0],k.pots[1] if len(ts)==2 else -1):
        if f<0:X.extend((0,0,0,0,0))
        else:
            l=k.first[f][s]
            X.extend((1,norm(dist[f][s]),norm(dist[f][q]),l==5,moves[l]//4==q//4))
    for u in (s,q):X.extend((u//4%k.w*.125,u//4//k.w*.125,u%4==0,u%4==1,u%4==2,u%4==3))
    X.extend(r.last==m0 for m0 in range(6))
    X.extend((norm(r.held),norm(r.idle),norm(r.freeze),norm(r.quiet),norm(r.clash),
              r.runs*.125,r.fills*.25,r.dishes*.5,norm(400-t)))
    base=[-100.]*9;target=[-1]*9
    def add(j,f,w):
        if f<0:return
        l=k.first[f][s];target[j]=f
        base[j]=w+.42*(l==5)-1.8*(moves[l]//4==q//4)
    for l in range(4):
        u=moves[l]
        if u//4!=s//4:base[l]=-5.3 if u//4==q//4 else -3.9
    base[4]=-3.35
    if h==9:add(5,g,1.9)
    if h==1:
        if need or y in (5,9):add(5,a,.5 if need else -.6);add(7,c,.8)
        if busy or lo==21 and y==3:
            w=-1.5 if not busy else -1.2 if y==5 and busy==1 else .85 if lo<=dist[b][s]+5 else -.25
            add(6,b,w);add(8,d,w+.25)
        if not need and y==5:base[4]=-.4
    if h in (3,5):
        ok=need if h==3 else busy
        for l,(po,u) in enumerate(zip(k.pots,ts)):
            if (u>20)==(h==3):add(5+l,po,.95-.36*(u-21) if h==3 else 1.1-.055*u)
            elif h==3 and not ok and u==lo:add(5+l,po,-.15)
        if len(it)<4:
            add(7,e,-3.1 if ok else .05)
            if m!=e and on+pl<3:add(8,m,-1.15 if y==1 and h==3 else -2.5)
    for l in range(5,9):
        f=target[l]
        if f<0 or moves[k.first[f][s]]//4!=q//4:continue
        for j,u in enumerate(moves[:4]):
            if u//4 not in (q//4,s//4):
                base[j]=max(base[j],base[l]+.55-.38*(dist[f][u]-dist[f][s]))
        base[4]=max(base[4],base[l]+.7)
    return np.asarray(X,np.float32),np.asarray(base,np.float32),target
def move(k,z,i,f):
    a=k.first[f][z[i]]
    if a==5 and f in k.pots:
        v=z[4][k.pots.index(f)]
        if (z[i+2]==5 and v!=0)or(z[i+2]==3 and v<=20):return 4
    return a
def act(k,z,i,r,t,models,w):
    if r.goal is None:
        x,base,target=features(k,z,i,r,t)
        y=base
        if w<1:y=y+(1-w)*score(x,models[0])
        if w>0:y=y+w*score(x,models[1])
        m=int(y.argmax())
        if r.repeat>=2 and not(z[2+i]==5 and 0<min(z[4])<20 and r.freeze<22):
            if (m if m<5 else move(k,z,i,target[m]))==r.last:
                y[m]-=min(13,2.3*r.repeat)
                m=int(y.argmax())
        r.jobs+=1
        if m<5:return m
        r.duration=0
        r.goal=target[m]
    r.duration+=1
    return move(k,z,i,r.goal)


