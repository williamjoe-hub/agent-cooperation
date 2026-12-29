"""Choose one interaction by comparing delayed teammate trajectories.

Each projection is a compact time-expanded graph. The other cook occupies a
time-dependent obstacle. At a station, branch on all productive interactions,
with per-station arrival poses retained to account for the next trip.
"""
from functools import lru_cache
from operator import itemgetter
from concert26 import Member, motion, closest
from dynamics import encode, advance17, step
from freight24 import layout, path, stock_value
from district25 import speed
from work13 import area
MODE=0

@lru_cache(8192)
def offer(k,s,q,h,v,ts):
    if h!=3 or v==5 or max(ts)<=20:return ()
    geo=layout(k)
    if not geo.passable[3]:return ()
    d=k.dist;L=k.link
    o=k.onions[0]
    pots=tuple(p for p,t in zip(k.pots,ts)if t>20)
    if v==3 and max(ts)==21 and min(ts)<=20:return ()
    anchor=k.goals[0]if v==9 else min(pots,key=lambda p:d[p][q])if v==3 else None
    back=min(d[p][s]+L[p,o]for p in pots)
    options=[]
    for c in geo.passable[3]:
        if d[c][s]>6:continue
        if d[c][s]+L[c,o]>back-2:continue
        if anchor is None:
            before=d[o][q];after=d[c][q];prep=0
        else:
            before=L[anchor,o];after=L[anchor,c];prep=d[anchor][q]
        if prep+after+2<d[c][s]:continue
        if before<after+1:continue
        benefit=min(L[o,p] for p in pots)-min(L[c,p]for p in pots)
        if benefit<1:continue
        score=benefit+.75*(back-d[c][s]-L[c,o])+.6*(before-after)-.3*abs(prep+after-d[c][s])
        if score>=4.1:options.append((-score,c))
    return tuple(c for _,c in sorted(options)[:1])

def sites(k,s,h,v,ts,it):
    low,high=min(ts),max(ts)
    if h==9:return k.goals
    if h==1:
        options=k.onions if high>20 or v==5 and low<=9 else ()
        if low<=20 and (high<=20 or v!=5):options+=k.plates
        for c,w in it:
            if w==9 or w==3 and high>20 or w==5 and low<=20:options+=(c,)
        return options
    if h==3:
        options=tuple(p for p,t in zip(k.pots,ts)if t>20 or (v==5 and t<=12))
    else:
        options=tuple(p for p,t in zip(k.pots,ts)if t<=20 or t==21 and v==3)
    if not options:
        d=closest(k,s,it)
        if d is not None:options+=(d,)
    return options

@lru_cache(18432)
def exits(k,z,belief):
    s,q,h,v,ts,it=z
    g=layout(k); w=k.w
    targets=[]
    opts=sites(k,s,h,v,ts,it)
    if belief[2] and h==3 and not it:opts+=offer(k,s,q,h,v,ts)
    if not opts:return ()
    for c in opts:
        targets.extend((c,f,mask)for f,mask in g.faces[c])
    limit=max(k.dist[c][s]for c in opts)+4
    if h==5:limit=max(limit,min(ts)+3)
    if h==3 and max(ts)<=20:limit=max(limit,min(ts)+5)
    limit=min(limit,26)
    reach=1<<(s//4)
    hist=[]
    prev=orders=delay=0
    pct=belief[-1]
    progress=5
    out=[]
    for dt in range(limit):
        progress+=pct
        if progress>=10:
            progress-=10
            b,y,u,t,a,r=motion(k,q,v,h,ts,it,belief)
        else:
            b,y,u,t,a,r=4,q,v,advance17(ts),it,0
        dst=1<<(y//4)
        live=reach&~dst
        if not live:
            b,y,u,t,a,r=4,q,v,advance17(ts),it,0
            dst=1<<(q//4)
            live=reach
            delay+=1
        ready=prev&reach
        if ready or not dt:
            for target in targets[:]:
                c,f,m=target
                if not(ready&m or not dt and f==s):continue
                if m&dst and y//4==q//4:continue
                if c in k.pots:
                    timer=ts[k.pots.index(c)]
                    if h==5 and timer>0 or h==3 and timer<=20:continue
                alt=4 if m&dst else b
                result,r0=step(k,(f,q,h,v,ts,it),5,alt)
                if result[2]!=h:
                    seq=path(g,hist,f)
                    out.append((c,result,orders+r0,seq,delay+(alt!=b)))
                    targets.remove(target)
                elif c not in k.pots:
                    targets.remove(target)
        if not targets:break
        hist.append(live)
        prev=live
        reach=(live|live<<1|live>>1|live<<w|live>>w)&g.floor&~dst
        q,v,ts,it=y,u,t,a
        orders+=r
    return tuple(out)

@lru_cache(32768)
def value(k,z,mode):
    if not mode:return stock_value(k,z)
    s,q,h,v,ts,it=z
    total=0.
    geo=layout(k)
    d=k.dist
    good=0
    for p,t in zip(k.pots,ts):
        if t>20:total+=.193*(23-t)
        else:
            total+=.755-.006*t-.009*geo.service[p]
            good+=1
    for x,a,other in ((s,h,v),(q,v,h)):
        if a==9:total+=.963-.014*d[k.goals[0]][x]
        elif a==3 and max(ts)>20:
            total+=max(.025,.151-.012*min(d[p][x]for p,t in zip(k.pots,ts)if t>20))
        elif a==5 and good:
            total+=max(0.,.156-.011*min(max(d[p][x],t+1)for p,t in zip(k.pots,ts)if t<=20))
        elif a==1:
            dist=d[k.onions[0]][x]
            if good and (other!=5 or good>1):dist=min(dist,d[k.plates[0]][x])
            total+=max(-.04,.055-.009*dist)
        else:total-=.029
    if h==v==5 and good<2:total-=.15
    if h==v==3 and max(ts)==21 and min(ts)<=20:total-=.1
    for c,a in it:
        if a==9:total+=.72
        if a==3:total+=max(.0,.074-.009*min(k.link[c,p]for p in k.pots))
    return total

CONFIG=((36,3,5,1,True),(42,4,5,0,True),(57,4,5,1,False),(30,3,5,1,False),
        (47,4,6,1,True),(35,3,5,0,False),(67,5,6,1,True),(47,4,5,1,False))
@lru_cache(4096)
def evaluate(k,root,belief,horizon,config):
    span,width,tick,func,multi=CONFIG[config]
    final=horizon<=span
    limit=min(horizon,span)
    rate=speed(k)
    price=(.57+.04*belief[-1])/rate
    base=value(k,root,func)
    pool=[{}for _ in range(limit+1)]
    pool[0][root]=(0.,root,0,0,0.,None,())
    seen={}
    best={}
    options={}
    for p,bucket in enumerate(pool):
        if not bucket:continue
        # Preserve diverse first choices for comparisons near the root.
        chosen=sorted(bucket.values(),key=itemgetter(0),reverse=True)
        cap=width
        for rank,z,t,n,bonus,c0,seq in chosen:
            sig=z,n
            if seen.get(sig,999)<=t:continue
            seen[sig]=t
            arcs=exits(k,z,belief)
            if not arcs:continue
            cap-=1
            val=value(k,z,func)
            for c,y,gain,actions,wait in arcs:
                dt=t+len(actions)
                count=n+gain
                if seen.get((y,count),999)<=dt:continue
                next_c=c if not t else c0
                first=actions if not t else seq
                if not t and (c not in options or len(actions)<len(options[c])):
                    options[c]=actions
                after=value(k,y,func)
                extra=bonus+.007*(limit-min(dt,limit))*(gain+after-val)-.007*wait-.032*(c in k.counters and z[2]!=1)-.024*(c in k.counters and z[2]==1 and y[2]!=9)
                score=count+after-base+extra-price*dt
                if final and dt<=limit and gain:
                    score0=count+extra-.003*dt
                    if score0>best.get(next_c,(-99,))[0]:best[next_c]=(score0,first)
                if dt>=limit:
                    if final:score=n+.28*(after-base)+extra-.004*dt-.2
                    if score>best.get(next_c,(-99,))[0]:best[next_c]=(score,first)
                    continue
                dest=pool[max(p+1,dt//tick)]
                if y not in dest or score>dest[y][0]:
                    dest[y]=score,y,dt,count,extra,next_c,first
            if not cap:break
    if not best:
        return tuple((c,-.04*len(seq),seq)for c,seq in options.items())
    high=max(r[0]for r in best.values())
    return tuple((c,score-high,seq)for c,(score,seq)in best.items())

def plan(k,z,i,r,h,mode):
    root=(z[i],z[1-i],z[2+i],z[3-i],z[4],z[5])
    span,width,tick,func,multi=CONFIG[mode]
    choices={}
    paths={}
    for n,(belief,p)in enumerate(r.beliefs(k,z,i,multi)):
        if n!=1 and not r.refused:belief=belief[:2]+(True,)+belief[3:]
        result=evaluate(k,root,belief,min(h,span+1),mode)
        for c,d,seq in result:
            choices[c]=choices.get(c,0.)+p*max(.005,.30+d)
            if c not in paths:paths[c]=seq
    if choices:
        c=max(choices,key=choices.get)
        return c,paths[c]
    return None,()

def observed(k,z,i,r,h):
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if r.queue and r.marker==(w,v,tuple(t<=20 for t in ts),it):
        p,a=r.queue[-1]
        if p==s and (a>=4 or k.moves[s][a]//4!=q//4 or r.still<=1):
            if a==5 and r.target in k.pots and w==5 and ts[k.pots.index(r.target)]!=0:return
            r.queue.pop()
            return a
def attempt(k,z,i,r,h,mode):
    if r.retreat:
        r.retreat-=1
        return
    if r.count>=4 or r.clash>=2 or r.dry>=37:
        r.queue.clear()
        r.retreat=4
        return
    a=observed(k,z,i,r,h)
    if a is not None:return a
    if r.used>=145 or h<4:return
    r.used+=1
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    r.queue=[]
    c,seq=plan(k,z,i,r,h,mode)
    if not seq:
        r.retreat=3
        return
    r.target=c
    r.marker=w,v,tuple(t<=20 for t in ts),it
    for a in seq:
        r.queue.append((s,a))
        s=k.moves[s][a]
    r.queue.reverse()
    return r.queue.pop()[1]

def choose(e,o,old):
    k=e.k
    if area(k)<0:return old(e,o)
    if not hasattr(e,'tandem26'):e.tandem26=Member()
    r=e.tandem26
    i=e.role;z=encode(k,o)
    r.learn(k,z,i)
    if not hasattr(r,'stock_wait'):r.stock_wait=0
    r.stock_wait=r.stock_wait+1 if z[5] else 0
    if not hasattr(r,'refused'):r.refused=False
    if r.stock_wait>=15 and not r.offer:r.refused=True
    from freeze26 import escape
    a=escape(k,z,i,r,o['remaining'],MODE)
    if a is None and r.available():a=attempt(k,z,i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)





