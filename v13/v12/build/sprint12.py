"""Look for deliveries that could still arrive by closing time."""
from functools import lru_cache
from heapq import nlargest
from dynamics import step
from cross import predict, routes
from robust import intent
from service8 import anticipate

@lru_cache(8192)
def closeby(k,s):
    d=k.dist
    def best(cs):
        return min((d[c].get(s,90)for c in cs),default=90)
    return best(k.onions),best(k.plates),best(k.goals),tuple(d[p].get(s,90)for p in k.pots)
@lru_cache(65536)
def options(k,s,x,t,items):
    w=k.w
    off=(-w,w,1,-1)
    here=s//4
    have=dict(items)
    s1=min(t);s2=max(t)
    def possible(c,r):
        if c in k.pots:
            tick=t[k.pots.index(c)]
            return x==3 and tick>20 or x==5 and tick<=r
        if x==9:return c in k.goals
        if x==1:
            if c in k.onions:return s2>20
            if c in k.plates:return s1<=21
            return c in have
        return c in k.counters and c not in have and ((x==3 and (s1<=20 or k.ring))or x==5 and s1>20)
    out=[]
    if possible(here+off[s%4],0):out.append(5)
    for b,p in enumerate(k.moves[s][:4]):
        if p//4!=here or p!=s and possible(here+off[b],3):out.append(b)
    out.append(4)
    return tuple(out)
@lru_cache(131072)
def advance(k,s,h,t,items,end):
    o,b,g,p=closeby(k,s)
    if h==9:return 88-1.6*g
    if h==5:
        eta=min((max(p[j],v+1)for j,v in enumerate(t)if v<=20),default=25)
        return (13 if end else 9)-.92*eta
    if h==3:
        dt=min((p[j]+3*(v-21)for j,v in enumerate(t)if v>20),default=18)
        return (0 if end else 13)-.9*dt
    if items:
        for c,v in items:
            if v==5:b=min(b,k.dist[c].get(s,99))
            elif v==3:o=min(o,k.dist[c].get(s,99))
    return -.93*(min(b,o+4)if min(t)<=20 else o)
POT=[60-.64*t for t in range(21)]+[32,15,0]
def estimate(k,z,h):
    s,q,x,y,t,items=z
    end=h<=23
    return (sum(POT[v]if v<=20 or not end else 0 for v in t)+
        advance(k,s,x,t,items,end)+advance(k,q,y,t,items,end)-
        17*(x==y==5 and max(t)>20))
@lru_cache(32768)
def nextmove(k,z,j,style):
    if style<3:return predict(k,z,j,style)
    if style<10:return intent(k,z,j,style-3)
    return anticipate(k,z,j,style-10)
@lru_cache(1536)
def solve(k,i,z,style,h,width):
    j=1-i
    beam=[(z,0,0,())]
    seen={z:0}
    best=(0,0,())
    for t in range(h):
        buf={}
        for state,count,area,path in beam:
            b=nextmove(k,state,j,style)
            for a in options(k,state[i],state[i+2],state[4],state[5]):
                v,r=step(k,state,*((b,a)if i else(a,b)))
                n=count+r
                if seen.get(v,-1)>=n:continue
                seen[v]=n
                q=area+n
                p=path+((state,a),)
                if r and (n,-t)>best[:2]:best=(n,-t,p)
                if t< h-1:
                    score=n*100+estimate(k,v,h-t-1)+q*.09
                    buf[v]=(score,(v,n,q,p))
        if not buf:break
        beam=[p[1]for p in nlargest(width,buf.values(),key=lambda v:v[0])]
    return best[2]

def choose(e,obs,z,variant,original):
    h=obs["remaining"];i=e.role;k=e.k
    a=e.response
    if e.active or k.bridge or k.feed or h>55 or a.acc<12:return original(e,obs)
    if not hasattr(e,'resolver12'):
        err=min(a.scores)/a.acc
        typ=min(range(3),key=a.scores.__getitem__)
        e.resolver12=typ if err<.12 else a.generic.mode+3 if a.generic.mode<=5 else -1
        e.err12=err
        e.searched12=0
        e.plan12=[]
    style=e.resolver12
    if style<0:return original(e,obs)
    limit,width,safe={1:(55,17,False),2:(44,34,False),3:(35,18,True),4:(55,43,True),5:(48,24,True)}[variant]
    if h>limit or e.err12>.12 and variant==5:return original(e,obs)
    if e.plan12 and e.plan12[-1][0]!=z:e.plan12.clear()
    if not e.plan12 and e.searched12<7 and h>=3:
        e.searched12+=1
        plan=solve(k,i,z,style,h,width)
        if not plan or safe and len(plan)>=h and e.err12>.13:e.resolver12=-1
        else:e.plan12=list(reversed(plan))
    if not e.plan12:return original(e,obs)
    a.reset_motion()
    act=e.plan12.pop()[1]
    a.last=a.generic.last=act
    return act

