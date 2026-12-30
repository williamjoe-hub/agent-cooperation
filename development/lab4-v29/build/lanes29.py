"""Move between task decisions, preserving legal interactions and the agreed objective."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from atrium25 import degree
from option25 import paths,FAR
from sprout25 import load,logits
from forkact25 import choose as meal

ROOT=Path(__file__).parent
OPTIONS={}
@lru_cache(12)
def drive(tag):
    return load(ROOT/('steer29_'+tag+'.npz'))
def one(out,u,n):
    out.extend(int(u==j)for j in range(n))
def scale(a):
    return .125*max(-12,min(12,a))
def encode(a,z,t,action,mode):
    opt=a.pick
    if opt<0 or opt>=12 or action>=4:return
    i=a.i;k=a.k;w=k.w
    s=z[i];p=s//4;q=z[1-i];y=q//4
    c=a.target[opt]
    if c<0 or k.moves[s][action]//4==p:return
    d=paths(k,s)[c].d
    dist=lambda x,y:abs(x%w-y%w)+abs(x//w-y//w)
    m=dist(p,y)
    if d<=2 and m>2 or m>4 and not mode&1:return
    front=k.moves[q][q%4]//4
    pressing=m<=2 or a.jam>0 or y==k.moves[s][action]//4
    rush=t>=380 or z[i+2]==9
    scores=[-80.]*5
    for u in range(5):
        v=k.moves[s][u];l=v//4
        extra=paths(k,v)[c].d+1-d
        if u==action:scores[u]=.65
        elif u==4:
            if pressing and a.tail<2:scores[u]=-.68-.36*(rush or a.tail>0)
        elif l!=p:
            if l==y:continue
            if extra<=0:scores[u]=0.
            elif pressing and extra<=2:scores[u]=-.53*extra-.51*rush
            elif m<=3 and extra==1:scores[u]=-.83
    if sum(v>-40 for v in scores)<=1:return
    out=[]
    for b in (0,1):
        u=z[i^b];cell=u//4
        one(out,cell%w-1,7);one(out,cell//w-1,7);one(out,u%4,4);one(out,(1,3,5,9).index(z[2+(i^b)]),4)
        out.extend((degree(k,cell)*.25,scale(a.still[b]),scale(a.hold[b]),a.still[b]>=3))
    for loc,v in zip(k.pots,z[4]):
        out.extend((v==0,v<=20,v==21,v==22,v==23,min(v,20)*.05,v<=6,v<=13,scale(paths(k,s)[loc].d),scale(paths(k,q)[loc].d)))
    one(out,opt,12);one(out,action,4);one(out,a.last,6)
    for n in range(5):one(out,a.actions[n]if len(a.actions)>n else -1,10)
    for n in range(2):one(out,a.events[n]if len(a.events)>n else -1,7)
    out.extend((scale(m),scale(d),scale(paths(k,s,y).get(c,FAR).d-d),scale(paths(k,q)[c].d),
                scale(front%w-p%w),scale(front//w-p//w),rush,pressing,a.jam/6.,scale(a.empty),scale(a.tail),scale(a.blocked),
                t*.0025,t>=350,d<3,m<3))
    goals=(k.onions[0],k.plates[0],k.goals[0],*k.pots)
    moves=k.moves[q]
    for u in range(5):
        v=k.moves[s][u];l=v//4
        out.extend((scores[u]>-40,u==action,scores[u]if scores[u]>-40 else 0,l==y,l==p,l==front,l==a.before[0],l==a.before[1],degree(k,l)*.25,
                    dist(y,l)*.125,dist(front,l)*.125,scale(paths(k,v)[c].d),scale(paths(k,v)[c].d+1-d),scale(paths(k,v,y).get(c,FAR).d-d)))
        for b in range(4):
            f=moves[b]//4
            out.extend((f==l,f==p and l==y,f!=y and f!=l and dist(l,f)<=1))
        for b in goals:
            r=paths(k,q)[b]
            out.append(r.first<4 and moves[r.first]//4==l)
        out.extend((scale(l%w-c%w),scale(l//w-c//w)))
    out.extend([0.]*(352-len(out)))
    return np.asarray(out,'f'),np.asarray(scores,'f')
def steer(a,z,t,action,args):
    tag,mode,level=args
    code=encode(a,z,t,action,mode)
    if code is None:return action
    x,h=code
    h[action]+=.25*level
    return int(logits(x,h,drive(tag)).argmax())
def choose(a,z,t,p,perturb):
    action=meal(a,z,t,p,perturb)
    m=getattr(a,'m27',None)
    if action>=4 or m not in OPTIONS:return action
    return steer(a,z,t,action,OPTIONS[m])

