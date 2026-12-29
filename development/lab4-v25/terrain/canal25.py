"""Two-room service scheduling. Both sides walk while the next counter arrives."""
from functools import lru_cache
from operator import itemgetter
from dynamics import encode,step
from weather25 import advance,joint,predict,Log
MODE=0

@lru_cache(4096)
def leg(k,s,c):
    actions=[]
    while True:
        a=k.first[c][s]
        actions.append(a)
        if a==5:return s,tuple(actions)
        s=k.moves[s][a]

@lru_cache(64)
def rate(k):
    L=k.link
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    return min(max(3*(L[o,x]+L[x,o])+L[x,b]+L[b,y]+L[y,o]-L[x,o],
                   3*(L[x,p]+L[p,x])+L[p,y]+L[y,p]+L[p,g]+L[g,x]-L[p,x])
               for p in k.pots for x in k.bridge for y in k.bridge)

@lru_cache(24576)
def expand(k,i,z,sty):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    left=s in k.feed
    incoming=False
    wait=0
    if left:
        if h==1:
            raw=sum(max(t-20,0)for t in ts)
            stock=sum(a==3 for c,a in it if c in k.bridge)+(v==3)
            bowls=sum(a==5 for c,a in it if c in k.bridge)+(v==5)
            targets=()
            if stock<3 and (stock<raw or min(ts)<=14 or v==9):targets+=k.onions
            if bowls<=int(max(ts)<=20) and (min(ts)<23 or stock>=2):targets+=k.plates
            if not targets and len(it)<len(k.bridge)-1:targets=k.onions
        else:
            targets=k.bridge
            wait=4
    else:
        if h==1:
            targets=tuple(c for c,w in it if s in k.dist[c])
            incoming=True
            wait=3
        elif h==9:targets=k.goals
        elif h==3:targets=tuple(p for p,t in zip(k.pots,ts)if t>20)
        else:
            targets=tuple(p for p,t in zip(k.pots,ts)if t<=20)
            wait=20
        if not targets and h in (3,5):
            occupied=dict(it)
            a=min((k.dist[c][s],c)for c in k.counters if c not in occupied and s in k.dist[c])
            targets=(a[1],)
    timeline=[]
    earned=0
    horizon=22 if incoming else max((k.dist[c][s]for c in targets),default=0)+wait
    horizon=min(26,max(5,horizon))
    dishes=it
    for t in range(horizon):
        b,nq,nv,nt,ni,r=advance(k,q,v,h,ts,it,sty)
        timeline.append((q,v,ts,it,earned,b))
        q,v,ts,it=nq,nv,nt,ni
        earned+=r
        if incoming and ni!=dishes:
            dishes=ni
            for c,w in ni:
                if c not in targets and s in k.dist[c]:targets+=(c,)
    choices=[]
    for c in targets:
        f,seq=leg(k,s,c)
        first=len(seq)-1
        last=horizon if incoming else min(horizon,first+wait+1)
        for t in range(first,last):
            q,v,ts,it,earned,b=timeline[t]
            if c in k.counters:
                w=dict(it).get(c)
                if h==1:
                    if w is None and not (b==5 and i==1):continue
                    if w==5 and min(ts)>20 or w==3 and max(ts)<=20:continue
                elif w is not None and not(b==5 and i==1):continue
            elif c in k.pots:
                clock=ts[k.pots.index(c)]
                if h==5 and clock>0:continue
            before=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
            end,gain=joint(k,before,i,5,b)
            if end[2+i]==h:continue
            if incoming and (end[2+i]==5 and min(end[4])>20 or end[2+i]==3 and max(end[4])<=20):continue
            path=seq if t==first else seq[:-1]+(4,)*(t-first)+(5,)
            choices.append((end,earned+gain,path,t-first))
            break
    if not choices:
        duration=min(horizon-1,5)
        q,v,ts,it,earned,_=timeline[duration]
        end=(q,s,v,h,ts,it)if i else(s,q,h,v,ts,it)
        if end!=z:choices.append((end,earned,(4,)*duration,duration))
    return tuple(choices)

HOT=tuple(.554+.0074*(20-t)for t in range(21))+(.35,.175,0.)
@lru_cache(24576)
def progress(k,z):
    s,q,h,v,ts,it=z
    if s not in k.feed:s,q,h,v=q,s,v,h
    u,w=ts
    active=(u<=20)+(w<=20)
    plates=sum(a==5 for c,a in it if c in k.bridge)
    veg=sum(a==3 for c,a in it if c in k.bridge)
    gain=HOT[u]+HOT[w]
    gain+=.04*(h==3)+.04*(h==5 and active>plates)
    if v==9:gain+=.853
    elif v==5:gain+=.104 if active else -.015
    elif v==3:gain+=.113
    gain+=.073*min(2,veg)+.067*min(active,plates)+.014*min(1,plates)
    return gain

@lru_cache(4096)
def forecast(k,i,z,sty,h,cap,width):
    terminal=h<=cap
    limit=min(h,cap)
    base=rate(k)
    price=.88/max(23,base)
    pools=[{} for _ in range(limit+1)]
    pools[0][z]=(0.,z,0,(),0.,0)
    seen={}
    best=-999;result=()
    actual=(0,-999)
    key=itemgetter(0)
    for index,pool in enumerate(pools):
        if not pool:continue
        for _,state,count,path,bonus,idle in sorted(pool.values(),key=key,reverse=True)[:width]:
            dt=len(path)
            if seen.get((state,count),999)<dt:continue
            val=progress(k,state)
            for child,r,seq,delay in expand(k,i,state,sty):
                d=dt+len(seq)
                total=count+r
                if seen.get((child,total),999)<=d:continue
                seen[child,total]=d
                value=progress(k,child)
                plus=bonus+.0029*(limit-d)*(r+value-val)-.0025*delay
                score=total+value-d*price+plus
                if r and d<=h and (total,-d)>actual:
                    actual=total,-d
                    if terminal:result=path+seq
                if d>=limit:
                    if terminal and actual[0]:continue
                    if score>best:best,result=score,path+seq
                    continue
                dest=pools[max(index+1,d//5)]
                if child not in dest or dest[child][0]<score:
                    dest[child]=(score,child,total,path+seq,plus,idle+delay)
        pools[index]=None
    return result

def attempt(k,z,i,r,h):
    if not k.bridge or not k.feed or len(k.pots)!=2:return
    r.see(k,z,i)
    if not r.accept(k,z,i,7):return
    if r.count>=3:
        r.route.clear()
        return
    if not r.route:
        cap,width=((114,7),(149,9),(89,5),(137,13),(91,9))[MODE]
        seq=forecast(k,i,z,r.style,min(cap+1,h),cap,width)
        if not seq:return
        r.commit(k,z,i,seq,46)
    return r.route.pop()[1]

def choose(e,o,old):
    if not e.k.bridge:return old(e,o)
    if not hasattr(e,'canal25'):e.canal25=Log()
    r=e.canal25
    a=attempt(e.k,encode(e.k,o),e.role,r,o['remaining'])
    return r.send(e,o,old,a)
