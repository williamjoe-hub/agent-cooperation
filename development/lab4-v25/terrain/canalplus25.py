"""Supply timeline search with timed plate offers and future stock reservations."""
from functools import lru_cache
from operator import itemgetter
from dynamics import encode
from canal25 import leg,rate
from weather25 import advance,joint,Log
MODE=0
OPTIONS=((139,12,5,0),(171,16,6,1),(134,12,5,2),(153,15,6,3))

@lru_cache(32768)
def expand(k,i,z,style,var):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    feed=s in k.feed
    stock=dict(it)
    veg=sum(a==3 and c in k.bridge for c,a in it)
    bowls=sum(a==5 and c in k.bridge for c,a in it)
    arriving=not feed and h==1
    maxwait=0
    if feed:
        if h==1:
            active=sum(t<=20 for t in ts)
            raw=sum(max(0,t-20)for t in ts)
            targets=()
            if veg<2+(var in (1,3)) and (raw>veg+(v==3)or min(ts)<=12 or v in (9,5)):
                targets+=k.onions
            if (bowls+(v==5)<active+(min(ts)>=21 and min(ts)<=22 or 21 in ts) or not bowls and (veg>=2 or not raw)) and bowls<2:
                targets+=k.plates
            if not targets and veg<3:targets=k.onions
        else:
            targets=k.bridge
            maxwait=8 if h==5 else 4
    elif h==1:
        targets=tuple(c for c,w in it if s in k.dist[c])
    elif h==3:
        targets=tuple(p for p,t in zip(k.pots,ts)if t>20)
    elif h==5:
        targets=tuple(p for p,t in zip(k.pots,ts)if t<=20)
        maxwait=20
    else:targets=k.goals
    if not feed and h in (3,5) and not targets:
        spaces=[c for c in k.counters if c not in stock and s in k.dist[c]]
        if spaces:targets=(min(spaces,key=lambda c:k.dist[c][s]),)
    limit=22 if arriving else max((k.dist[c][s]for c in targets),default=0)+maxwait
    limit=min(28,max(limit,4))
    timeline=[]
    earned=penalty=0
    for dt in range(limit):
        b,nq,nv,nt,ni,r=advance(k,q,v,h,ts,it,style)
        timeline.append((q,v,ts,it,earned,b,penalty))
        if dt and feed and b in (4,5) and nv==v:
            penalty+=.85 if v==1 else .55
        if arriving and ni!=it:
            targets+=tuple(c for c,w in ni if c not in targets and s in k.dist[c])
        q,v,ts,it=nq,nv,nt,ni
        earned+=r
    choices=[]
    for c in targets:
        f,moves=leg(k,s,c)
        first=len(moves)-1
        last=limit if arriving else min(limit,first+maxwait+1)
        stored=None
        for dt in range(first,last):
            q,v,ts,it,earned,b,debt=timeline[dt]
            if stored:
                base,hand,clocks=stored
                # Deliver immediately, or keep the plate until an onion is committed.
                if hand==v and clocks==ts:continue
                if not (v!=hand and v!=1 or v==1 and min(ts)<=10 or dt-base>=6):continue
            if c in k.counters:
                u=dict(it).get(c)
                if h==1:
                    if u is None and not (b==5 and i==1):continue
                    if u==5 and min(ts)>20 or u==3 and max(ts)<=20:continue
                elif u is not None and not (b==5 and i==1):continue
            if c in k.pots and h==5 and ts[k.pots.index(c)]!=0:continue
            before=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
            end,gain=joint(k,before,i,5,b)
            if end[2+i]==h:continue
            if arriving and (end[2+i]==5 and min(end[4])>20 or end[2+i]==3 and max(end[4])<=20):continue
            seq=moves if dt==first else moves[:-1]+(4,)*(dt-first)+(5,)
            choices.append((end,earned+gain,seq,debt+.07*(dt-first)))
            if feed and not stored and var in (0,1,3) and (h==5 and 8<=min(ts)<=20 or h==3 and min(ts)<=14 and v==1):
                stored=dt,v,ts
            else:break
    if not choices:
        duration=min(4,limit-1)
        q,v,ts,it,earned,b,debt=timeline[duration]
        end=(q,s,v,h,ts,it)if i else(s,q,h,v,ts,it)
        if end!=z:choices.append((end,earned,(4,)*duration,debt+.05*duration))
    return tuple(choices)

LEVEL=tuple(.595+.006*(20-t)for t in range(21))+(.362,.181,0)
@lru_cache(32768)
def quality(k,z):
    s,q,h,v,ts,it=z
    if q in k.feed:s,q,h,v=q,s,v,h
    d,L=k.dist,k.link
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    raw=[p for p,t in zip(k.pots,ts)if t>20]
    active=[(p,t)for p,t in zip(k.pots,ts)if t<=20]
    need=sum(max(0,t-20)for t in ts)
    val=LEVEL[ts[0]]+LEVEL[ts[1]]
    veg=[c for c,t in it if c in k.bridge and t==3]
    bowls=[c for c,t in it if c in k.bridge and t==5]
    if h==3 and need>len(veg):val+=.042
    elif h==5 and len(active)>len(bowls):val+=.047
    elif h==1:val+=max(0.,.033-.005*min(d[o][s],d[b][s]))
    for c in veg[:max(0,need-(v==3))]:
        reach=min((L[c,p]for p in raw),default=12)
        val+=max(.015,.11-.006*reach)
    val+=.071*min(max(0,len(active)-(v==5)),len(bowls))
    if v==9:val+=.96-.013*d[g][q]
    elif v==5 and active:val+=max(.0,.15-.008*min(max(d[p][q],t+1)for p,t in active))
    elif v==3 and raw:val+=.167-.012*min(d[p][q]for p in raw)
    elif v==1 and (veg or bowls):
        val+=max(.0,.064-.007*min(d[c][q]for c in veg+bowls))
    return val

@lru_cache(4096)
def forecast(k,i,z,style,h,mode):
    cap,width,tick,var=OPTIONS[mode]
    last=h<=cap
    limit=min(h,cap)
    price=.93/max(24,rate(k))
    bins=[{}for c in range(limit+1)]
    bins[0][z]=(0.,z,0,(),0.)
    seen={}
    best=-999
    result=()
    actual=(0,-999)
    key=itemgetter(0)
    for n,bucket in enumerate(bins):
        if not bucket:continue
        quota=width
        for _,x,orders,path,bonus in sorted(bucket.values(),key=key,reverse=True):
            t=len(path)
            if seen.get((x,orders),999)<=t:continue
            seen[x,orders]=t
            if last and x[i] in k.feed and h-t<=28 and orders+1>=actual[0]:
                q,v,held,ts,it=x[1-i],x[3-i],x[2+i],x[4],x[5]
                for dt in range(1,h-t+1):
                    b,q,v,ts,it,r=advance(k,q,v,held,ts,it,style)
                    if r:
                        if (orders+1,-t-dt)>actual:
                            actual=orders+1,-t-dt
                            result=path+(4,)*dt
                        break
            base=quality(k,x)
            edges=expand(k,i,x,style,var)
            if not edges:continue
            for child,r,seq,debt in edges:
                d=t+len(seq)
                served=orders+r
                if seen.get((child,served),999)<=d:continue
                if last and r and d<=h and (served,-d)>actual:
                    actual=served,-d
                    result=path+seq
                value=quality(k,child)
                extra=bonus+.0023*(limit-d)*(r+value-base)-(.006 if var!=3 else .012)*debt
                rank=served+value+extra-d*price
                if d>=limit:
                    if not actual[0] and rank>best:best,result=rank,path+seq
                    continue
                dest=bins[max(n+1,d//tick)]
                old=dest.get(child)
                if not old or rank>old[0]:
                    dest[child]=rank,child,served,path+seq,extra
            quota-=1
            if not quota:break
        bins[n]=None
    return result

def choose(e,o,old):
    k=e.k;i=e.role
    if not k.bridge:return old(e,o)
    if not hasattr(e,'canalplus'):e.canalplus=Log()
    r=e.canalplus
    z=encode(k,o)
    r.see(k,z,i)
    if not r.accept(k,z,i,9)or r.count>=4:return r.send(e,o,old,None)
    if not r.route:
        cap=OPTIONS[MODE][0]
        seq=forecast(k,i,z,r.style,min(cap+1,o['remaining']),MODE)
        if not seq:return r.send(e,o,old,None)
        r.commit(k,z,i,seq,51)
    return r.send(e,o,old,r.route.pop()[1])

