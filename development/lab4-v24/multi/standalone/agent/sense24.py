"""Online inverse dynamics and style posterior. No information crosses episodes."""
import math
from functools import lru_cache
import numpy as np
from dynamics import step
from cross import intend, routes

@lru_cache(1)
def load(path):
    with np.load(path,allow_pickle=False) as w:
        return tuple(w[k] for k in ('A','a','B','b','C','c'))

def inference(net,x):
    A,a,B,b,C,c=net
    h=np.maximum(0,np.asarray(x,dtype='f')@A+a)
    y=np.maximum(0,h@B+b)@C+c
    y=np.exp(y-y.max())
    return (y/y.sum()).tolist()

@lru_cache(4096)
def alternatives(k,s):
    # The menu is computed separately for pose-aware and cell-distance routing.
    r=routes(k,s)
    def head(f):
        return (k.first[f][s],r[f][1],k.dist[f][s]) if s in k.first[f] and f in r else (7,7,99)
    opts={f:head(f) for f in k.first}
    return opts

def rule(k,s,h,v,timers,items,cell,g):
    a=intend(k,s,h,v,timers,items,g)
    noise=(.05,.035,.025)[g]
    if a<0:
        noise+=(1-noise)*.15
        return 4,noise
    if a<4 and k.moves[s][a]//4==cell:
        noise+=(1-noise)*(.10 if g==2 else .25)
        return 4,noise
    return a,noise

class Style:
    def __init__(self,bank=None):
        self.net=bank
        self.prob=(.16,.16,.16,.10,.10,.10,.22)
        self.n=0
        self.previous=None
        self.last=4
        self.earlier=None
        self.moves={}
        self.events=[]
        self.lp=[0.,0.,0.]
        self.loss=[0,0,0]
        self.hold=0
        self.quiet=0
        self.block=0
        self.collision=0
        self.frozen=0
        self.clash=0
        self.nobserved=0
    def sent(self,u):
        self.last=u
        return u
    def update(self,k,z,i):
        o=self.previous;self.previous=z
        if o is None:return
        self.n+=1
        j=1-i
        self.frozen=self.frozen+1 if z==o else 0
        self.clash=self.clash+1 if k.moves[o[i]][self.last]//4!=z[i]//4 else 0
        self.quiet=self.quiet+1 if o[2:]==z[2:]else 0
        self.hold=self.hold+1 if z[j+2]==o[j+2]else 0
        s,q,h,v,ts,it=o[j],o[i],o[j+2],o[i+2],o[4],o[5]
        u=z[j]
        pos=s//4;other=q//4
        changed=z[j+2]!=h
        moved=u//4!=pos
        # An unchanged facing with no translation admits several possible actions.
        if changed:acts=(5,)
        elif moved or u!=s:acts=(u%4,)
        else:
            acts=tuple(b for b in range(6) if step(k,o,*((b,self.last) if i else (self.last,b)))[0]==z)
            if not acts:return
        blocked=bool(self.clash)
        self.collision+=blocked
        self.nobserved+=1
        nr=sum(b<5 for b in acts)
        matches=[]
        for g in range(3):
            b,f=rule(k,s,h,v,ts,it,other,g)
            mass=(1-f)*(b in acts)+.2*f*nr
            self.lp[g]+=math.log(max(.0003,mass))
            self.loss[g]+=int(b not in acts)
            matches.append(b in acts)
        k0=(s,h,v,tuple(min(21,p) for p in ts))
        known=self.moves.get(k0)
        self.moves[k0]=acts
        back=self.earlier==u//4 and moved
        self.earlier=pos
        near=any(x//4==other for x in k.moves[s][:4])
        resting=not moved and u==s and not changed
        turn=not moved and u!=s
        change=it!=z[5] and changed
        idle=resting and h!=5
        opts=alternatives(k,s)
        fill=tuple(c for c,p in zip(k.pots,ts)if p>20)
        heat=tuple(c for c,p in zip(k.pots,ts)if p<=20)
        if h==1:
            sites=k.onions+k.plates+tuple(c for c,w in it)
            main=(k.onions if fill else ())+ (k.plates if heat else ())+tuple(c for c,w in it)
        elif h==9:sites=main=k.goals
        else:sites=k.pots;main=fill if h==3 else heat
        def legal(cells):
            pose=goal=False;dist=99
            for c in cells:
                a,b,d=opts.get(c,(7,7,99))
                pose|=a in acts;goal|=b in acts
                if d<dist:dist=d
            return pose,goal,dist
        pose,goal,d=legal(main)
        nav,walk,w=legal(sites)
        valid=pose or goal
        swapping=back and not near
        wait=int(resting and not near and (h!=5 or not heat or min(ts)==0))
        actual=next(iter(acts))
        events=[
         known is not None,known==acts,len(acts)>1,changed,moved,turn,resting,back,swapping,
         near,blocked,near and idle,near and valid,resting and d==1,resting and d>1,wait,change,
         u%4==s%4 and moved,(u%4)^1==s%4 and moved,turn and not valid,not valid,
         pose,goal,pose and not goal,goal and not pose,nav,walk,nav and not walk,walk and not nav,
         not nav and not walk and moved,not nav and not walk and not near,
         not any(matches),not all(matches),not any(matches) and moved,not any(matches) and valid,
         not any(matches) and near,not any(matches) and not near,not any(matches) and not valid,
         not any(matches) and resting,not any(matches) and changed,not any(matches) and h==1,
         any(matches) and blocked,all(matches) and not valid,
         self.hold>12,self.hold>28,self.quiet>18,self.frozen>2,
         changed and z[j+2]==5 and not heat,changed and z[j+2]==3 and bool(heat),
         changed and z[j+2]==3 and v==3,changed and z[j+2]==5 and v==5,
         moved and actual in (0,1),abs(u//4-other)<2,
        ]
        for a in (1,3,5,9):
            events.extend((h==a,h==a and moved,h==a and not valid,h==a and not any(matches),h==a and resting))
        if not self.events:self.events=[0]*len(events)
        for k1,value in enumerate(events):
            if value:self.events[k1]+=1
        if self.net is not None and (self.n<32 or self.n%5==0):
            y=inference(self.net,self.features(k))
            top=max(self.lp)
            w=[math.exp(.9*(r-top)) for r in self.lp]
            self.prob=tuple([y[0]*v/sum(w)for v in w]+y[1:])
    def features(self,k):
        n=max(1,self.nobserved)
        return [e/n for e in self.events]+[a/n for a in sorted(self.loss)]+[v/n for v in sorted(self.lp)]+[n**-.5,math.log1p(n)/6,float(k.ring),float(bool(k.bridge)),float(len(k.pots)==1),len(k.floor)*.03,len(k.onions)*.5]

