"""A single worker can take a bundle across a wall without a hand-off from the teammate.
Travel times refer to complete orientation-aware interactions including cooking.
"""
from functools import lru_cache
from dynamics import encode,step
from robust import journeys
from road24 import INF, after, feed, stove, delivery, via, servelegs, Traffic
from work13 import enact

@lru_cache(128)
def shelves(k):
    rank=[]
    # A counter only pays off when the ingredient is loaded on one side
    # and unloaded on a different side. Allow no same-side re-grasp.
    for c in k.counters:
        sides=[x for x in k.moves if x//4+(-k.w,k.w,1,-1)[x%4]==c]
        if len(sides)<2:continue
        L=[min(k.dist[o].get(x,1000)for o in k.onions) for x in sides]
        offer=[]
        for p in k.pots:
            d=min(k.link[o,p]for o in k.onions)
            for i,x in enumerate(sides):
                for j,y in enumerate(sides):
                    if i!=j:
                        benefit=d-L[i]-k.dist[p].get(y,1000)
                        offer.append((benefit,-L[i],x,y))
        b,cost,x,y=max(offer)
        if b>=1 and cost>=-7:rank.append((b,cost,c,x,y))
    rank.sort(reverse=True)
    return tuple((c,a,b)for gain,d,c,a,b in rank[:4])

@lru_cache(8192)
def unload(k,s,block,c,dest,shelf_side):
    events={}
    for f,r in journeys(k,s,block).get(c,()):
        if f!=shelf_side:continue
        for y,t in journeys(k,f,block).get(dest,()):
            a=r+t
            if y not in events or len(a)<len(events[y]):events[y]=a
    return tuple(events.items())

@lru_cache(32768)
def restock(k,s,b,mask):
    result=[]
    slots=shelves(k)
    if mask.bit_count()<min(3,len(slots)):
        for j,(c,a,_)in enumerate(slots):
            if mask>>j&1:continue
            for y,r,u in via(k,b,s,k.onions,c):
                if y==a:result.append((y,len(r),mask|(1<<j),r,u))
    return tuple(result)

@lru_cache(32768)
def trips(k,s,b,mask,j):
    p=k.pots[j]
    opts=[(y,len(r),mask,r,u)for y,r,u in via(k,b,s,k.onions,p)]
    if mask:
        for u,(c,a,t)in enumerate(shelves(k)):
            if mask>>u&1:
                for y,route in unload(k,s,b,c,p,t):
                    opts.append((y,len(route),mask^(1<<u),route,c))
    return tuple(opts)

def timeafter(ts,n):return (after(ts[0],n),after(ts[1],n))if len(ts)==2 else(after(ts[0],n),)

@lru_cache(131072)
def value(k,s,ts,mask,count):
    if not count:return 0
    val=INF
    for j,u in enumerate(ts):
        if u>20:
            for y,n,key,r,c in trips(k,s,-1,mask,j):
                v=n+value(k,y,feed(ts,j,n),key,count)
                if v<val:val=v
        else:
            for g,r,t in servelegs(k,-1,s,j):
                n=max(len(r),u+1)+len(t)
                v=n+value(k,g,stove(ts,j,23,n),mask,count-1)
                if v<val:val=v
    if mask.bit_count()<3 and max(ts)>20:
        for y,n,key,r,c in restock(k,s,-1,mask):
            v=n+value(k,y,timeafter(ts,n),key,count)
            if v<val:val=v
    return val

def initial_options(k,s,h,ts,it,b,count,avoid):
    slots=shelves(k)
    mask=0;stock=dict(it)
    for bit,(cell,x,y)in enumerate(slots):
        if stock.get(cell)==3:mask|=1<<bit
    if h==9:
        for g,r in delivery(k,b,s):
            dt=len(r)
            yield dt+value(k,g,timeafter(ts,dt),mask,count-1),dt,r,0,-1
        return
    if h==1:
        for c,x in it:
            if x==9:
                for m,t in journeys(k,s,b).get(c,()):
                    for g,r in delivery(k,b,m):
                        dt=len(t)+len(r)
                        yield dt+value(k,g,timeafter(ts,dt),mask,count-1),dt,t+r,0,-1
    for j,u in enumerate(ts):
        p=k.pots[j]
        if u>20 and h in (1,3):
            if h==1:
                for y,dt,key,r,c in trips(k,s,b,mask,j):
                    if c==avoid:continue
                    v=dt+value(k,y,feed(ts,j,dt),key,count)
                    yield v,dt,r,1,p
            sources=tuple(c for c,v in it if v==3 and c!=avoid and c not in {x[0]for x in slots})
            if h==3 or sources:
                for y,r,c in via(k,b,s,()if h==3 else sources,p):
                    dt=len(r)
                    v=dt+value(k,y,feed(ts,j,dt),mask,count)
                    yield v,dt,r,1,p
        if u<=20 and h in (1,5):
            plates=k.plates+tuple(c for c,v in it if v==5 and c!=avoid)
            for y,r,c in via(k,b,s,()if h==5 else plates,p):
                if len(r)<=u:r=r[:-1]+(4,)*(u+1-len(r))+(5,)
                for g,t in delivery(k,b,y):
                    dt=len(r)+len(t)
                    v=dt+value(k,g,stove(ts,j,23,dt),mask,count-1)
                    yield v,dt,r+t,0,p
    if mask.bit_count()<3 and h in (1,3)and max(ts)>20:
        if h==1:
            for y,dt,key,r,c in restock(k,s,b,mask):
                if any(y==x and p in stock for p,x,t in slots):continue
                yield dt+value(k,y,timeafter(ts,dt),key,count),dt,r,2,-1
        else:
            for j,(c,a,t)in enumerate(slots):
                if c in stock:continue
                for y,r in journeys(k,s,b).get(c,()):
                    if y==a:
                        dt=len(r)
                        yield dt+value(k,y,timeafter(ts,dt),mask|(1<<j),count),dt,r,2,-1

def ranked(k,s,h,ts,it,q,g,w,block,count,variant):
    chosen=None
    for value_,dt,r,work,p in initial_options(k,s,h,ts,it,block,count,w.shelf):
        cost=value_+.015*dt+(1.5 if work==2 and w.since<24 else 0)
        if p>=0 and g in (3,5) and w.held<13 and k.dist[p].get(q,99)+1<=dt:
            if g==3 and work==1 and ts[k.pots.index(p)]==21:cost+=9
            elif g==5 and work==0 and ts[k.pots.index(p)]<=20:cost+=6
        rec=(cost,dt,r,work,p)
        if chosen is None or rec<chosen:chosen=rec
    return chosen

def act(e,z,w,remaining,variant=0):
    k=e.k;i=e.role
    if not shelves(k):return
    if w.t<9:return
    if w.clash>=2 and w.both:
        w.seq=[]
        return 4
    s,q,h,g,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    block=q//4
    count=1 if remaining<=80 else (3 if remaining>=161 and variant in (1,3) else 2)
    if w.seq and w.pos and w.pos[i]==s and w.pos[2:]==z[2:] and not w.clash:
        a=w.seq[0]
        if k.moves[s][a]//4!=block:
            w.seq.pop(0)
            w.pos,_=step(k,z,*((4,a)if i else(a,4)))
            return a
    w.seq=[]
    b=block if w.still>=6 or w.clash>=1 else -1
    answer=ranked(k,s,h,ts,it,q,g,w,b,count,variant)
    if answer is None and b>=0:
        answer=ranked(k,s,h,ts,it,q,g,w,-1,count,variant)
    if answer is None:return
    a=answer[2][0]
    target=k.moves[s][a]//4
    if target==block or a<4 and target==k.moves[q][q%4]//4:
        alt=ranked(k,s,h,ts,it,q,g,w,block,count,variant)
        if alt and alt[0]<answer[0]+8:
            answer=alt;a=answer[2][0]
        elif w.clash>=2:return
    if w.last>=19 and w.clash or w.same>=5 and w.still>=5:return
    w.pos,_=step(k,z,*((4,a)if i else(a,4)))
    w.seq=list(answer[2][1:])
    return a

def record(e,o):
    if not hasattr(e,'supply24'):e.supply24=Traffic()
    w=e.supply24;k=e.k;i=e.role
    z=encode(k,o);p=w.prev
    w.observe(k,z,i)
    w.both=bool(w.clash and k.moves[p[i]][w.move]//4!=p[i^1]//4)
    return z,w

def play(e,o,old,mode=0):
    z,w=record(e,o)
    n=w.t;count=w.hits[0]+2*w.hits[2]
    weak=(count*29<n or w.since>=33)
    active=(min(w.err)>=.11*w.epoch and n>=21 and (weak or w.still>=11))
    if mode in (0,1) or active:
        a=act(e,z,w,o['remaining'],mode)
        if a is not None:
            e.hits24=getattr(e,'hits24',0)+1
            w.move=enact(e,a)
            return w.move
    w.seq=[]
    w.move=old(e,o)
    return w.move

def take(e,o,orig,last,mode):
    return play(e,o,lambda x,y:last.choose(x,y,orig),mode)

