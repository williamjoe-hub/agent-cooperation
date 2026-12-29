"""Receding-horizon shelf logistics under a weak or unreliable co-worker."""
from robust import journeys
from functools import lru_cache
from dynamics import encode
from belief20 import Belief
from detect20 import evidence

SHELVES=(12,21,30,39)
@lru_cache(1024)
def possibilities(k,s,h,p0,p1,blocked=-1):
    paths=journeys(k,s,blocked)
    def face(c,side=0):
        return [(c,q,a) for q,a in paths.get(c,()) if side==0 or q//4==side]
    if h==1:
        actions=face(9)
        for c in SHELVES:actions.extend(face(c,c+1))
        actions.extend(face(61))
    elif h==3:
        actions=face(6)+face(32)
        if s//4 % 9<=2:
            for c in SHELVES:actions.extend(face(c,c-1))
    elif h==5:
        actions=face(6)+face(32)
    else:actions=face(17)
    return tuple(actions)

def events(k,s,h,p,q,stock,blocked=-1):
    for c,a,path in possibilities(k,s,h,0,0,blocked):
        dt=len(path);move=path[0];w=stock
        rem=0;new=1
        if h==1:
            if c==61:
                if min(p,q)>20:continue
                new=5
            elif max(p,q)>20:
                new=3
                if c!=9:
                    j=1<<SHELVES.index(c)
                    if not w&j: continue
                    w-=j
            else:continue
        elif h==3:
            if c==6:
                if p<=20:continue
            elif c==32:
                if q<=20:continue
            else:
                if w.bit_count()>=3:continue
                j=1<<SHELVES.index(c)
                if w&j:continue
                w+=j
        elif h==5:
            t=p if c==6 else q
            if t>20:continue
            if dt==1 and t>0:move=4
            dt=max(dt,t+1);new=9
        else:rem=1
        np=p if p>20 else max(0,p-dt)
        nq=q if q>20 else max(0,q-dt)
        if c==6:np=23 if h==5 else 19 if p==21 else p-1
        if c==32:nq=23 if h==5 else 19 if q==21 else q-1
        yield dt,(a,new,np,nq,w),rem,c,move,path

@lru_cache(72000)
def cost(k,s,h,p,q,stock,n):
    if n<=0:return 0
    best=999
    for dt,nx,r,_,_,_ in events(k,s,h,p,q,stock):
        elapsed=dt+cost(k,*nx,n-r)
        if elapsed<best:best=elapsed
    return best

def choose24(e,o,z,r,mode):
    k=e.k;i=e.role
    s,b,h,g,ps,its=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    p,q=ps
    if h==5 and min(ps)>20 or h==3 and max(ps)<=20:return
    if any(v!=3 and c in SHELVES for c,v in its):return
    stock=sum(1<<SHELVES.index(c) for c,v in its if c in SHELVES and v==3)
    n=1 if mode==1 else 2 if mode in (2,4,7,8)else 3
    if o['remaining']<45:n=1
    behind=b//4
    if r.repeat>=7 or r.freeze>=32:return
    options={}
    for bl in ((behind,-1)if r.still>0 or r.clash else (-1,)):
        for dt,nx,x,c,u,path in events(k,s,h,p,q,stock,bl):
            penalty=0.
            if bl==-1 and r.still>0:
                pos=s
                for j,t in enumerate(path):
                    pos=k.moves[pos][t]
                    if pos//4==behind:
                        penalty=min(15.,(1.+r.still)/(1.+j))+(3. if r.clash else 0.)
                        break
            if mode in (5,6,7,8):
                if h==1 and g==5 and c==61 and not (p<=20 and q<=20):penalty+=7.
                if h==1 and g==3 and c==9 and stock>0 and q==21 and p==23:penalty+=2.
                if h==3 and c==32 and r.still>=12 and behind==31:penalty+=8.
            if mode in (6,8) and h==3 and c in SHELVES and r.loads>=1:penalty+=2.
            options[bl,c,nx[:1]]=dt,nx,x,c,u,penalty
    if not options:return
    for count in range(n,0,-1):
        v=min((dt+cost(k,*nx,count-rwd)+pen,dt,c,u)for dt,nx,rwd,c,u,pen in options.values())
        if v[0]<=o['remaining']:break
    tt,dt,c,u=v
    if tt>=900:return
    if r.last==u and u!=4 and r.repeat>=4:return
    e.tag24=[c,tt,count,r.still]
    return u
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'solo24'):
        e.solo24=Belief();e.solo24.still=0
    r=e.solo24
    predictor,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,predictor)
    r.still=r.still+1 if r.old is not None and z[1-i]//4==r.old[1-i]//4 else 0
    r.update(k,z,i);r.infer(coef)
    mode=type(e).mode
    if r.n>=8 and (mode<10 or r.error()>=.5 and r.clan==2):
        a=choose24(e,o,z,r,mode%10)
        if a is not None:
            e.response.reset_motion();e.exchange.clear()
            return r.sent(a)
    return r.sent(old(e,o))
