"""Connected kitchens. A time-expanded reachability search reserves each predicted partner step."""
from functools import lru_cache
from operator import itemgetter
from dynamics import encode,advance17
from freight24 import path,layout,merit,stock_value
from weather25 import Log,joint,advance,predict
from work13 import area

MODE=0
BINS=((130,10,5,0),(158,14,5,1),(136,11,5,2),(160,16,5,3),(120,8,4,1),(188,18,6,1))

@lru_cache(16)
def speed(k):
    g=layout(k)
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    L=k.link
    best=99.
    for p in k.pots:
        v=min([L[o,p]+L[p,o]]+[L[o,c]+L[c,o]+L[c,p]+L[p,c]for c in g.passable[3]])
        serve=min([L[b,p]]+[L[b,c]+L[c,p]for c in g.passable[5]])
        finish=min([L[p,x]]+[L[p,c]+L[c,x]for c in g.passable[9]])
        # Assuming symmetric walking paths, close the workload over one soup.
        best=min(best,.5*(2*v+v/2+min(L[p,b]+L[x,o],L[x,b]+v/2)+serve+finish))
    return min(51,max(17,best+1.5))

@lru_cache(8192)
def relays(k,s,h,limit,rich):
    d,L=k.dist,k.link
    g=layout(k)
    end=k.goals if h==9 else k.pots
    start=k.pots if h==9 else k.onions if h==3 else k.plates
    current=tuple(d[p][s]for p in end)
    spots=[]
    for c in g.passable[h]:
        dist=d[c][s]
        delta=min(dist+L[c,t]-orig for t,orig in zip(end,current))
        carry=min(L[c,t]+L[t,c]for t in end)
        reset=min(L[c,p]for p in start)
        if delta<=3 or dist<=4:
            spots.append((.42*delta+.47*carry+.52*(dist+reset),dist,c))
    if len(spots)<limit and rich and h in (3,5):
        for c in k.counters:
            if c in g.passable[h] or len(g.faces[c])<2 or d[c][s]>4:continue
            score=d[c][s]+min(L[c,t]for t in end)
            spots.append((score+5,d[c][s],c))
    return tuple(c for _,_,c in sorted(spots)[:limit])

def candidates(k,s,h,v,ts,it,variant):
    mn,mx=min(ts),max(ts)
    rich=variant in (1,3)
    if h==1:
        sites=k.onions
        if mn<=21 or mn==22 and v==3 and rich:sites+=k.plates
        if it:sites+=tuple(c for c,w in it if w!=5 or mn<=21)
    else:
        if h==9:sites=k.goals
        elif h==3:sites=tuple(p for p,t in zip(k.pots,ts)if t>20 or t<=13 and v in (1,5))
        else:sites=tuple(p for p,t in zip(k.pots,ts)if t<=20 or t==21 and v==3)
        occupied=dict(it)
        if len(it)<(3 if rich else 2):
            sites+=tuple(c for c in relays(k,s,h,3 if rich else 2,rich)if c not in occupied)
        if not sites or h==5 and (v==5 or mn>20) or h==3 and mx<=21:
            options=[c for c in k.counters if c not in occupied and c not in sites]
            if options:sites+=(min(options,key=lambda c:k.dist[c][s]),)
    c=s//4+(-k.w,k.w,1,-1)[s%4]
    if c in k.counters and c in sites and len(sites)>1:
        sites=tuple(t for t in sites if t!=c)
    return sites

@lru_cache(24576)
def edges(k,z,i,sty,variant):
    j=1-i
    s,q,h,v,ts,it=z[i],z[j],z[2+i],z[2+j],z[4],z[5]
    g=layout(k)
    sites=candidates(k,s,h,v,ts,it,variant if variant<4 else 0)
    if variant>=4 and h!=1 and len(it)<2:
        from bay25 import pickup
        face=s//4+(-k.w,k.w,1,-1)[s%4]
        for c in pickup(k,s,q,h,v,ts,variant):
            if c not in sites and c!=face and c not in dict(it):sites+=(c,)
    if not sites:return ()
    targets=[]
    for c in sites:
        targets.extend((c,f,mask) for f,mask in g.faces[c])
    lim=max(k.dist[c][s]for c in sites)+5
    if h==5:lim=max(lim,min(ts)+3)
    if h==3 and max(ts)<=20:lim=max(lim,min(ts)+6)
    lim=min(lim,27)
    w=k.w
    bits=1<<(s//4)
    prev=0
    hist=[]
    earned=delay=0
    out=[]
    waiting={}
    for dt in range(lim):
        b,nq,nv,nt,ni,r=advance(k,q,v,h,ts,it,sty)
        dst=1<<(nq//4)
        live=bits&~dst
        if not live:
            b,nq,nv,nt,ni,r=4,q,v,advance17(ts),it,0
            dst=1<<(q//4)
            live=bits;delay+=1
        ready=prev&bits
        if ready or not dt:
            for target in targets[:]:
                c,f,m=target
                if not(ready&m or not dt and f==s):continue
                if m&dst and nq//4==q//4:continue
                a=4 if m&dst else b
                if target in waiting:
                    initial,clock,oldv=waiting[target]
                    if dt-initial>6:
                        targets.remove(target)
                        continue
                    if a!=5 and v==oldv and ts==clock:continue
                    if v==oldv and dt-initial<2:continue
                if c in k.pots:
                    t=ts[k.pots.index(c)]
                    if h==5 and t!=0 or h==3 and t<=20 and not (a==5 and v==5 and i==1):
                        if h==5 and t>20 and v!=3:targets.remove(target)
                        continue
                before=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
                end,r0=joint(k,before,i,5,a)
                if end[2+i]!=h:
                    seq=path(g,hist,f)
                    out.append((end,earned+r0,seq,delay+int(a!=b)))
                    # A delayed pickup can keep a busy partner working on raw ingredients.
                    if variant in (2,3) and target not in waiting and v in (1,3,5) and (c in k.plates or c in k.counters or h==3 and c in k.pots and ts[k.pots.index(c)]==21):
                        waiting[target]=dt,ts,v
                        continue
                    targets.remove(target)
                elif c not in k.pots:targets.remove(target)
        if not targets:break
        hist.append(live);prev=live
        bits=(live|live<<1|live>>1|live<<w|live>>w)&g.floor&~dst
        q,v,ts,it=nq,nv,nt,ni
        earned+=r
    return tuple(out)

@lru_cache(3072)
def solve(k,z,i,style,h,mode):
    cap,width,bucket,var=BINS[mode]
    final=h<=cap
    horizon=min(h,cap)
    rate=speed(k)
    price=.95/rate
    bins=[{}for u in range(horizon+1)]
    bins[0][z]=(0.,z,0,0,0.,None,None)
    seen=[{}for _ in range(2*horizon+5)]
    best=-9999
    result=None
    key=itemgetter(0)
    success=(0,-999)
    for index,pool in enumerate(bins):
        if not pool:continue
        for parent in sorted(pool.values(),key=key,reverse=True)[:width]:
            _,state,t,n,bonus,_,_=parent
            if seen[n].get(state,999)<t:continue
            val=stock_value(k,state)
            for child,r,seq,delay in edges(k,state,i,style,var):
                d=t+len(seq)
                total=n+r
                history=seen[total]
                if history.get(child,999)<=d:continue
                history[child]=d
                if final and r and d<=h and (total,-d)>success:
                    success=total,-d
                    result=parent,seq
                value=stock_value(k,child)
                extra=bonus+.0029*(horizon-d)*(r+value-val)-.006*delay
                score=total+value+extra-d*price
                if d>=horizon:
                    if not success[0] and score>best:best,result=score,(parent,seq)
                    continue
                dst=bins[max(index+1,d//bucket)]
                old=dst.get(child)
                if old is None or old[0]<score:dst[child]=score,child,d,total,extra,parent,seq
        bins[index]=None
    if result:
        ancestor,seq=result
        while ancestor[5] is not None:
            seq=ancestor[6]+seq
            ancestor=ancestor[5]
        return seq
    return ()

def plan(k,z,i,r,h,mode):
    r.see(k,z,i)
    old=r.active
    if not r.accept(k,z,i,8):return
    if r.count>=3:
        r.route.clear()
        return
    if not r.route:
        cap,width,bucket,var=BINS[mode]
        seq=solve(k,z,i,r.style,min(h,cap+1),mode)
        if not seq:
            r.cool=3
            r.active=False
            return
        r.commit(k,z,i,seq,48)
    return r.route.pop()[1]

def choose(e,o,old):
    if area(e.k)<0:return old(e,o)
    if not hasattr(e,'district25'):e.district25=Log()
    r=e.district25
    a=plan(e.k,encode(e.k,o),e.role,r,o['remaining'],MODE)
    return r.send(e,o,old,a)
