"""Small residual policy over logistics choices. All counters belong to one rollout."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from robust import journeys
from concert26 import Member
from work13 import area
from dynamics import encode
MODE=0

@lru_cache(2048)
def distances(k,pos,block=0):
    out={}
    for c,rows in journeys(k,pos,block).items():
        f,path=rows[0]
        out[c]=len(path),path[0],f
    return out

@lru_cache(24)
def geometry(k):
    moves=(-k.w,k.w,1,-1)
    degree={p:sum(p+a in k.floor for a in moves)for p in k.floor}
    sites=k.onions+k.plates+k.goals+k.pots
    return moves,degree,sites

class Pilot:
    def __init__(self):
        self.hold=[0,0]
        self.still=[0,0]
        self.counts=[[0]*7 for _ in range(2)]
        self.loads=[[0]*2 for _ in range(2)]
        self.jam=self.blocked=self.since=self.loop=0
        self.prev=-1
        self.slot=-1
        self.before=None
        self.last=4
        self.t=0
        self.active_steps=0
        self.trace=None

    def watch(self,k,z,i):
        old=self.before;self.before=z
        if old is None:return
        self.t+=1
        tick=False
        moves,degree,sites=geometry(k)
        for side in (0,1):
            j=i^side
            s,q,h,v=old[j],z[j],old[j+2],z[j+2]
            self.still[side]=self.still[side]+1 if s//4==q//4 else 0
            self.hold[side]=self.hold[side]+1 if h==v else 0
            cnt=self.counts[side]
            cnt[6]+=int(s//4!=q//4)
            if h==v:continue
            c=s//4+moves[s%4]
            at_pot=c in k.pots;goal=c in k.goals
            if at_pot and h==3:self.loads[side][k.pots.index(c)]+=1
            cnt[0]+=int(v==3);cnt[1]+=int(v==5)
            cnt[2]+=int(h==3 and at_pot)
            cnt[3]+=int(v==9 and at_pot)
            cnt[4]+=int(h==9 and goal)
            cnt[5]+=int(h!=1 and c in k.counters)
            tick|=at_pot or goal
        self.since=0 if tick else self.since+1
        s,p=old[i],z[i]
        hit=k.moves[s][self.last]//4!=p//4
        self.blocked=self.blocked+1 if hit else 0
        self.jam=min(6,self.jam+2)if hit else max(0,self.jam-1)
        self.loop=min(7,self.loop+2)if self.prev==p//4 and s//4!=p//4 else max(0,self.loop-1)
        self.prev=s//4
        if old[2+i]!=z[2+i]:self.loop=0
        if self.slot<0:return
        c=self.chosen
        if (old[2+i]!=z[2+i] or self.slot==5 or self.t-self.start>=17 or self.blocked>=2 or self.loop>=4 or c<0
            or c in k.counters and dict(old[5]).get(c)!=dict(z[5]).get(c)):
            self.slot=-1
            return
        h,v=z[2+i],z[3-i]
        hot=sum(t<=20 for t in z[4])
        if c in k.pots and ((h==3)!=(z[4][k.pots.index(c)]>20)):
            self.slot=-1
        if h==1 and (self.oldhot!=hot or v!=self.oldv and (v==5 or self.oldv==5)):
            self.slot=-1
        if self.last==5:self.slot=-1

    def features(self,k,z,i,t):
        s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        low,high=min(ts),max(ts)
        need=sum(max(0,t-20)for t in ts)
        hot=sum(t<=20 for t in ts)
        moves,degree,sites=geometry(k)
        p,r=distances(k,s),distances(k,q)
        x=[t/400,400-t<44,400-t<23,400-t<12,min(1,(400-t)/48),
           need/6,need==1,need==0,hot*.5,low<=4,low<=11,high<=20,
           k.ring,high==21,high==22,self.jam/6,self.loop/7,min(1,self.since/24)]
        for b in (0,1):
            who=i^b
            pos,hand,block=z[who],z[who+2],z[who^1]//4
            x.extend(hand==g for g in (1,3,5,9))
            x.extend([degree[pos//4]/4,min(1,self.hold[b]/20),min(1,self.still[b]/11),self.hold[b]>=23,self.still[b]>=6])
            x.extend(min(1.45,a*(1.4 if n==6 else 18)/(t+26))for n,a in enumerate(self.counts[b]))
            walk=distances(k,pos)
            detour=distances(k,pos,block)
            for c in sites:
                d,first,_=walk[c]
                x.extend([min(d,20)*.07,min(7,detour.get(c,(90,))[0]-d)/7,k.moves[pos][first]//4==block])
        L=k.link
        for m,c in enumerate(k.pots):
            t0=ts[m];d0=p[c][0];d1=r[c][0]
            x.extend(t0==n for n in (0,21,22,23))
            x.extend([t0<=20,min(20,t0)*.05,t0<=3,t0<=10,d0<d1,d1<=2,d0<=2])
            for a in sites[:3]:
                x.extend([L[a,c]*.075,L[c,a]*.075])
            for b in (0,1):
                x.append(min(1.45,self.loads[b][m]*22/(t+25)))
                dist=k.dist[sites[1]][z[i^b]]+L[sites[1],c]
                x.extend([t0<=20 and dist>=t0,min(1,max(0,t0-dist)/12)])
            x.append(min(1,max(0,L[sites[0],c]+L[c,sites[0]]-8)/12))
        x.extend(L[sites[a],sites[b]]*.075 for a,b in ((0,1),(1,0),(2,0),(2,1),(3,4)))
        x.extend((p[c][0]-r[c][0])*.08 for c in sites)
        stock=dict(it);dump=rack=-1;discard=priority=999
        for c in k.counters:
            if c not in p:continue
            g=stock.get(c)
            if not g:
                cost=2*p[c][0]+k.dist[sites[1 if h==3 else 0]][p[c][2]]
                if cost<discard:dump,discard=c,cost
            else:
                score=p[c][0]-(60 if g==9 else 8 if g==5 and hot and v!=5 else 0)
                if (g==9 or g==3 and need or g==5 and hot) and score<priority:
                    rack,priority=c,score
        x.extend([0 if rack<0 else p[rack][0]*.08,stock.get(rack)==3,stock.get(rack)==5])
        x.extend([0.]*(144-len(x)))
        hints=[-90.]*6
        target=[-1]*6
        if h==1:
            if need or v==5:
                target[0]=sites[0]
                hints[0]=.7-.12*p[sites[0]][0]-(1.7 if v==3 and need==1 else 0)-(1.5 if need==0 else 0)
            if hot or low==21 and v==3:
                target[1]=sites[1]
                hints[1]=(1.65 if hot and low<=12 else .36 if hot else -1.35)-.12*p[sites[1]][0]-(2.85 if v==5 and hot==1 else 0)
            if rack>=0:
                target[2]=rack
                hints[2]=(6.0 if stock[rack]==9 else 1.03 if stock[rack]==5 else .75)-.13*p[rack][0]
        elif h in (3,5):
            for m,c in enumerate(k.pots):
                t0=ts[m]
                if h==3 and t0>20:
                    cost=p[c][0]+.48*L[c,sites[0]]+2.4*(t0-21)
                    target[m]=c
                    hints[m]=1.8-.22*cost-(1.1 if t0==21 and v==3 and r[c][0]<p[c][0] else 0.)
                elif h==5 and t0<=20:
                    cost=max(p[c][0],t0+1)+.62*L[c,sites[2]]
                    target[m]=c
                    hints[m]=1.94-.22*cost-(1.1 if v==5 and r[c][0]<p[c][0] else 0.)
            if max(hints)<-50 and dump>=0:target[3]=dump;hints[3]=0.
        elif h==9:
            target[4]=sites[2];hints[4]=0.
        if max(hints)<-50 or self.jam>=3 or self.loop>=4:
            hints[5]=-1.25 if max(hints)>-50 else 0.
        return np.asarray(x,'f'),np.asarray(hints,'f'),target

    def action(self,k,z,i):
        s,q,h,v=z[i],z[1-i],z[2+i],z[3-i]
        c=self.chosen
        degree=geometry(k)[1]
        options=k.moves[s]
        if c<0:
            best=-999;move=4
            for a,y in enumerate(options[:4]):
                x=y//4
                if x==s//4 or x==q//4:continue
                score=degree[x]*2+(x!=self.prev)*4-(x==k.moves[q][q%4]//4)*3
                if score>best:best,move=score,a
            return move
        d,a,_=distances(k,s)[c]
        if a==5:
            if h==5 and c in k.pots and z[4][k.pots.index(c)]>0:return 4
            return 5
        hit=options[a]//4==q//4
        conflict=options[a]//4==k.moves[q][q%4]//4
        if hit or self.jam or conflict and not self.still[1]:
            other=distances(k,s,q//4).get(c)
            if other and (other[0]<=d+3+self.jam or hit and self.still[1]>=6):return other[1]
            if hit and self.jam>=2:
                if other:return other[1]
                if self.still[1]<9:
                    best=999;move=4
                    for u,pos in enumerate(options[:4]):
                        x=pos//4
                        if x==q//4 or x==s//4:continue
                        score=k.dist[c][pos]-3*degree[x]
                        if score<best:best,move=score,u
                    return move
            if not hit and conflict and self.jam:return 4
        return a

    def decide(self,k,z,i,t,net):
        self.trace=None
        if self.slot<0:
            x,hints,target=self.features(k,z,i,t)
            A,a,B,b,C,c=net
            prediction=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            self.slot=int(np.argmax(prediction[:6]+hints))
            self.start=self.t
            self.oldhot=sum(v<=20 for v in z[4])
            self.oldv=z[3-i]
            self.chosen=target[self.slot]
            self.trace=x,hints,self.slot
        return self.action(k,z,i)
@lru_cache(12)
def load(net):
    with np.load(net,allow_pickle=False)as weights:
        return tuple(weights[g]for g in 'AaBbCc')
def choose(e,o,old):
    k=e.k
    if area(k)<0:return old(e,o)
    if not hasattr(e,'tempo26'):e.tempo26=(Member(),Pilot())
    r,b=e.tempo26
    z=encode(k,o);i=e.role
    r.learn(k,z,i)
    b.watch(k,z,i)
    a=None
    if r.available():
        code,at=divmod(MODE,10000)
        net=load(Path(__file__).resolve().parent/'train'/f'job{code}_{at}.npz')
        a=b.decide(k,z,i,o['step'],net)
    else:b.slot=-1
    b.last=r.send(e,o,old,a)
    return b.last

