"""Schedule countertop bundles and exact loaded walks under a moving obstruction."""
from functools import lru_cache
from robust import journeys
from dynamics import encode,step
from work13 import enact
from bridgepg24 import Watch,forecast,advance
from larder24 import shelves,unload,trips,restock,timeafter,via,delivery,servelegs,INF,feed,stove

@lru_cache(8192)
def reachable(k,s,block,mask):
    opts=[]
    for y,n,j,p,c in restock(k,s,block,mask):
        cell=next(c for i,(c,a,b)in enumerate(shelves(k))if (j^mask)==(1<<i))
        opts.append((y,n,j,p,c,cell))
    return tuple(opts)

@lru_cache(262144)
def span(k,s,ts,mask,left):
    """Finish a target number of services with either shelf facing and real cooldown."""
    if left<=0:return 0
    answer=INF
    for j,t in enumerate(ts):
        if t>20:
            for y,n,a,p,c in trips(k,s,-1,mask,j):
                price=n+span(k,y,feed(ts,j,n),a,left)
                if price<answer:answer=price
        else:
            for y,r,g in servelegs(k,-1,s,j):
                n=max(t+1,len(r))+len(g)
                price=n+span(k,y,stove(ts,j,23,n),mask,left-1)
                if price<answer:answer=price
    if mask.bit_count()<3 and max(ts)>20:
        for y,n,a,p,c in restock(k,s,-1,mask):
            price=n+span(k,y,timeafter(ts,n),a,left)
            if price<answer:answer=price
    return answer

def stockmask(k,it):
    return sum((c,3)in it and 1<<j or 0 for j,(c,a,b) in enumerate(shelves(k)))

def alternatives(k,s,h,ts,it,mask,b):
    S=shelves(k);full=dict(it)
    if h==9:
        for y,r in delivery(k,b,s):yield y,r,-1,9,mask,-1
        return
    if h==1:
        for c,kind in it:
            if kind==9:
                for x,r in journeys(k,s,b).get(c,()):
                    for y,g in delivery(k,b,x):yield y,r+g,-1,9,mask,c
    for j,t in enumerate(ts):
        g=k.pots[j]
        if t>20 and h in (1,3):
            if h==1:
                for y,n,q,r,c in trips(k,s,b,mask,j):
                    yield y,r,j,3,q,c
            sources=tuple(c for c,v in it if v==3 and not any(c==d for d,a,f in S))
            if h==3 or sources:
                for y,r,c in via(k,b,s,() if h==3 else sources,g):yield y,r,j,3,mask,c
        elif t<=20 and h in (1,5):
            sources=k.plates+tuple(c for c,v in it if v==5)
            for x,r,c in via(k,b,s,() if h==5 else sources,g):
                if len(r)<=t:r=r[:-1]+(4,)*(1+t-len(r))+(5,)
                for y,g in delivery(k,b,x):yield y,r+g,j,5,mask,c
    if max(ts)>20 and mask.bit_count()<3:
        if h==1:
            for y,n,q,r,c,cell in reachable(k,s,b,mask):
                if cell not in full:yield y,r,-1,2,q,c
        elif h==3:
            d=journeys(k,s,b)
            for bit,(c,a,f)in enumerate(S):
                if c in full:continue
                for y,r in d.get(c,()):
                    if y==a:yield y,r,-1,2,mask|(1<<bit),c

def eval_forecast(k,ts,v,y,d,j,task,left,mask,plan,adjust):
    if not plan or left<=1:return v
    eta,u,job,p=plan
    p=min(.91,p)
    if task==job and u==j and (job==5 or ts[j]==21):
        if eta<=d:return v+(6 if task==3 else 12)*p
        return v
    if eta>d+5:return v
    if eta>d:
        p*=.7
        if job==5 and ts[u]>=d:return v
    delay=min(d,eta)
    advance1=advance(ts,delay,job,u)
    if j>=0 and ((task==3)!=(advance1[j]>20)):return v
    advance2=advance(advance1,d-delay,task,j)
    n=left-int(task in (5,9))-int(job==5)
    new=d+span(k,y,advance2,mask,n)
    return v+max(-35,min(28,(new-v)))*p*adjust

def penalty(k,z,i,w,r,blocked):
    s,q=z[i],z[1-i]
    other=q//4
    dest=k.moves[q][q%4]//4
    blocked_soon=0
    extra=0.
    for l,a in enumerate(r[:13]):
        v=k.moves[s][a]
        if v//4==other:
            blocked_soon=1
            x=3.0+min(10,w.still)*.72+3.4*min(3,w.clash)
            if w.t>=10 and w.idle<=4:x*=.5
            if w.repeated>=14:x+=5
            extra+=max(.18,1-l*.078)*x
            if l==0:extra+=4 if w.clash or w.still>=2 else 0
            break
        if l==0 and dest==v//4 and v//4!=s//4:
            extra+=4;blocked_soon=1
        if l<3 and w.pred.get((q,z[3-i]),{}).get(v//4,0)>=3:
            extra+=1.8;blocked_soon=1
        s=v
    return extra,blocked_soon

def decision(e,z,w,remaining,mode):
    k=e.k;i=e.role
    s,q,h,g,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    left=1 if remaining<68 else 3 if mode%4 in (1,2) and remaining>=152 else 2
    mask=stockmask(k,it)
    plan=forecast(k,z,i,w,1)if mode%4<3 else None
    opts=[]
    for b in (-1,q//4):
        if b>=0 and opts and not min(opts)[1] and not w.clash:break
        for y,r,j,task,newmask,c in alternatives(k,s,h,ts,it,mask,b):
            n=len(r)
            new=advance(ts,n,task,j)
            v=n+span(k,y,new,newmask,left-int(task in (5,9)))
            if plan:v=eval_forecast(k,ts,v,y,n,j,task,left,newmask,plan,1. if mode%4==2 else .75)
            extra,risky=penalty(k,z,i,w,r,b)
            if task==2 and w.hits[0]>=3 and 22*w.hits[0]>w.t:extra+=1.4
            if task==2 and remaining<58:extra+=13.
            if task==2 and max(ts)<=21 and h==3:extra+=4.
            if task==3 and newmask<mask:extra-=.65
            if task==9:extra-=7.
            if task==5 and min(ts)==0 and w.lock>=12:extra-=min(6,w.lock*.14)
            if task==3 and h==g and g==3 and w.held<16 and ts[j]==21 and n>=k.dist[k.pots[j]].get(q,90):extra+=4.
            if task==2 and w.shelf==c:extra+=4
            opts.append((v+extra+n*.021,risky,n,r,task,y))
    if opts:return min(opts)

def play(e,o,old,mode):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'hopper24'):
        w=e.hopper24=Watch()
        w.oldseq=();w.station=None;w.ignore=0;w.lastmotion=0
        w.prior=()
    w=e.hopper24
    w.watch(k,z,i)
    s,q=z[i],z[1-i]
    def fallback():
        w.oldseq=()
        w.move=old(e,o)
        return w.move
    if w.t<12 or not shelves(k):return fallback()
    if mode>=4:
        low=(w.hits[0]+w.hits[2]*2)*30<w.t or w.since>=33 or w.held>=30 or w.still>12
        if low:w.drive=33
        if not w.drive:return fallback()
    if w.coupon or w.turn>25 and w.same>4 or w.clash>=3 or w.last>=24 and w.clash:
        if not w.coupon:w.coupon=7
        return fallback()
    if w.clash and w.strike and w.still<2:
        w.oldseq=();w.move=4
        return enact(e,4)
    todo=w.oldseq
    if todo and not w.clash and w.pos and w.pos[i]==s and w.pos[2:]==z[2:]:
        if k.moves[s][todo[0]]//4==q//4:todo=()
    else:todo=()
    if not todo:
        rec=decision(e,z,w,o['remaining'],mode)
        if rec is None:return fallback()
        todo=rec[3]
        if w.clash and k.moves[s][todo[0]]//4==q//4:
            w.coupon=5
            return fallback()
    w.oldseq=todo[1:]
    w.move=todo[0]
    w.pos,_=step(k,z,*((4,w.move)if i else(w.move,4)))
    e.hits24=getattr(e,'hits24',0)+1
    return enact(e,w.move)

