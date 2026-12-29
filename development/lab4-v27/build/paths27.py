"""Beam planning with a separate lane for the first cookable pot, and for delayed service."""
from functools import lru_cache
from operator import itemgetter
from clock25 import combined, yield_to, partial, flatten, plan as long_plan
from district25 import speed,edges
from weather25 import Log
from spring25 import eligible
from rivers25 import required
from work13 import area
from dynamics import encode

@lru_cache(64)
def costs(k):
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    L=k.link
    rows=[]
    for p in k.pots:
        turn=L[o,p]+L[p,o]
        take=L[b,p];finish=L[p,g]
        after=min(L[p,b]+L[g,o],L[p,o]+L[g,b])
        full=turn*2+L[o,p]+take+finish+after
        rows.append((turn,take,finish,full))
    return o,b,g,tuple(rows)
@lru_cache(64)
def skew(k):
    o,b,g,rows=costs(k)
    return any(turn<=9 and take>=8 for turn,take,finish,full in rows)
@lru_cache(65536)
def progress(k,z):
    # Each finished dish is worth one point. Credit partial jobs for remaining
    # cook-time saved and travel actually avoided, scaled to this kitchen's cycle.
    s,q,h,v,ts,it=z
    o,b,g,rows=costs(k);d=k.dist
    limit=max(34,min(rows[0][3],rows[1][3]))
    shortest=min(r[0] for r in rows)
    val=0.;loaded=[];needs=[]
    for p,t,(trip,take,finish,full) in zip(k.pots,ts,rows):
        if t>20:
            if t<23:
                val+=max(.07,.206+.003*(trip-11)-.0022*(full-limit))*(23-t)
            needs.append(p)
        else:
            val+=min(.82,max(.372,1.-(take+finish+4.25)/max(40.,.47*full+.53*limit)))-.004*min(17,t)
            loaded.append((p,t))
    for x,w in ((s,h),(q,v)):
        if w==9:
            val+=1.-d[g][x]/limit
        elif w==3 and needs:
            val+=max(.015,.175-min(d[p][x]for p in needs)/limit)
        elif w==5 and loaded:
            val+=max(.012,max((k.link[b,p]+3.5-d[p][x]-.22*max(0,t-d[p][x]))/limit for p,t in loaded))
        elif w==1:
            dt=min(d[o][x],d[b][x] if loaded else 45)
            val+=max(-.05,.073-.010*dt)
    for c,w in it:
        dist=min(d[c][s],d[c][q])
        if w==9:val+=max(.30,1.-(k.link[c,g]+dist+5)/limit)
        if w==5 and loaded:val+=max(.004,max((k.link[b,p]+.5-dist-k.link[c,p])/limit for p,t in loaded))
        if w==3 and needs:val+=max(.01,.16-(min(k.link[c,p]for p in needs)+dist+1)/limit)
    return val

# depth, width, step size, variant, diversity, reserve
CONFIG=((146,16,5,1,5,1),(174,22,6,7,7,1),(144,17,5,3,6,1),(151,17,5,1,7,0),(138,14,4,1,4,1),(172,20,6,2,8,1))

@lru_cache(2048)
def plan(k,z,i,style,h,mode):
    cap,width,tick,var,mix,reserve=CONFIG[mode]
    last=h<=cap;stop=min(h,cap)
    scale=speed(k)
    rate=max(15,scale*.54+min(row[3] for row in costs(k)[3])*.26)
    price=.84/rate
    pools=[{}for _ in range(stop+1)]
    pools[0][z]=(0.,z,0,0,0.,None,None)
    seen=[{}for _ in range(56)]
    ranker=itemgetter(0)
    best=-1.e5;found=None
    actual=(0,-999)
    for j,bucket in enumerate(pools):
        if not bucket:continue
        budget=width
        entries=sorted(bucket.values(),key=ranker,reverse=True)
        if mix and len(entries)>width:
            # Preserve alternatives where one cook handles a long dish trip or
            # where a different pot is on the critical path to the next order.
            themes=set();extras=[]
            for par in entries[:width*6]:
                _,x,t,n,_,_,_=par
                sk=(n,x[2+i],x[3-i],x[4][0]<x[4][1],bool(x[5]),min(x[4])<=20)
                if sk not in themes:
                    themes.add(sk)
                    if len(themes)>mix+1:break
                    extras.append(par)
            entries=extras+entries
        for par in entries:
            _,x,t,n,bonus,_,_=par
            if seen[n].get(x,999)<=t:continue
            seen[n][x]=t
            v0=progress(k,x)
            if last and h-t<=24 and n+1>=actual[0] and (x[3-i]in(5,9)or x[3-i]==1 and min(x[4])<=9):
                done=yield_to(k,x,i,style,h-t)
                if done and (n+1,-t-len(done))>actual:
                    actual=(n+1,-t-len(done));found=(par,done)
            arcs=combined(k,x,i,style,var)if reserve else edges(k,x,i,style,var)
            if not arcs:continue
            budget-=1
            for y,r,moves,delay in arcs:
                dt=t+len(moves);count=n+r
                if seen[count].get(y,999)<=dt:continue
                if last and r and count>=actual[0]:
                    gain,when=(r,len(moves))if dt<=h else partial(k,x,i,style,moves,h-t)
                    if gain and (n+gain,-t-when)>actual:
                        actual=(n+gain,-t-when);found=(par,moves[:when])
                val=progress(k,y)
                extra=bonus+.0028*(stop-dt)*(r+val-v0)-.014*delay
                rank=count+val+extra-dt*price
                if dt>=stop:
                    if not actual[0]and rank>best:best=rank;found=(par,moves)
                    continue
                dest=pools[max(j+1,dt//tick)]
                old=dest.get(y)
                if not old or rank>old[0]:dest[y]=(rank,y,dt,count,extra,par,moves)
            if not budget:break
        pools[j]=None
    return flatten(*found)if found else ()

def play(e,o,old,version=0):
    k=e.k
    if not required(k)or area(k) not in (2,3):
        import rivers25
        return rivers25.choose(e,o,old)
    if version==6 and skew(k):return old(e,o)
    if not hasattr(e,'rivers25'):e.rivers25=Log()
    log=e.rivers25
    i=e.role;z=encode(k,o);t=o['step'];h=400-t
    log.see(k,z,i)
    if not eligible(log,2)or log.count>=3:return log.send(e,o,old,None)
    if not log.route:
        if version>=6:seq=long_plan(k,z,i,log.style,min(h,155),0)
        else:seq=plan(k,z,i,log.style,min(h,CONFIG[version][0]+1),version)
        if not seq:
            log.cool=4;log.active=False
            return log.send(e,o,old,None)
        log.commit(k,z,i,seq,48)
    return log.send(e,o,old,log.route.pop()[1])

def trial(e,o,old,etc):
    import submission
    if not hasattr(submission,'routes27'):
        submission.own_prior26=lambda r,y:play(r,y,type(r).prior25,int(etc[0]))
        submission.routes27=True
    return old(e,o)


