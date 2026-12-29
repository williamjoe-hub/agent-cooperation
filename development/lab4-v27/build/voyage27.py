"""Event planning preserving choices for each pot, compared at equal future dispatch times."""
from functools import lru_cache
from operator import itemgetter
from clock25 import combined, partial, yield_to, flatten
from freight24 import stock_value
from paths27 import costs,progress,speed,area
from weather25 import Log
from spring25 import eligible
from dynamics import encode
import rivers25

# Time bins, deliberate delays, terminal objective, early recognition.
PLANS=((165,17,6,3,.38,.0025,0,2),
       (161,17,5,1,.70,.0016,1,0),
       (188,21,6,1,.68,.0019,2,2),
       (148,15,5,7,.59,.0025,0,2),
       (188,19,6,3,.91,.0015,3,2),
       (139,15,5,1,.60,.0027,2,4),
       (157,18,6,3,.75,.0016,4,2))
@lru_cache(65536)
def finished(k,z):
    # Upper bound on a dish in hand, lower credit while a pot is still cooking.
    o,b,g,rows=costs(k)
    d=k.dist;L=k.link
    s,q,h,v,ts,it=z
    food=0.;ready=[];free=[]
    for j,p in enumerate(k.pots):
        t=ts[j]
        if t>20:
            if t<23:food+=.143*(23-t)
            free.append(p)
            continue
        done=60
        for pos,carry in ((s,h),(q,v)):
            pickup=d[p][pos]if carry==5 else d[b][pos]+L[b,p]+(4 if carry!=1 else 0)
            if carry==1 and it:
                for c,w in it:
                    if w==5:pickup=min(pickup,d[c][pos]+L[c,p])
            done=min(done,max(pickup,t+1)+L[p,g])
        ready.append(done)
    for j,delay in enumerate(sorted(ready)):
        food+=max(.38,.88-.0145*delay-j*.045)
    for x,w in ((s,h),(q,v)):
        if w==9:food+=1.-min(.5,.017*d[g][x])
        elif w==3 and free:food+=max(.02,.133-.013*min(d[p][x]for p in free))
        elif w==1:food+=max(-.055,.044-.01*min(d[o][x],d[b][x] if ready else 55))
    for c,w in it:
        if w==9:food+=.71
        if w==3 and free:food+=.037
    return food
def theme(x,i,n):
    return (min(n,7),x[2+i],x[3-i],x[4][0]<x[4][1],len(x[5])!=0,min(x[4])<=20)

@lru_cache(2056)
def route(k,z,i,style,h,md):
    depth,limit,dt,v,mix,gamma,obj,_=PLANS[md]
    final=h<=depth;stop=min(h,depth)
    rate=max(16.,.66*speed(k)+.17*min(p[3]for p in costs(k)[3]))
    beta=.91/rate
    pools=[{}for _ in range(stop+1)]
    pools[0][z]=(0.,z,0,0,0.,None,None,0.,0,0.)
    top=itemgetter(0)
    done={}
    actual=(0,-999,0)
    score=-1.e8;found=None
    for j,bucket in enumerate(pools):
        if not bucket:continue
        # Keep alternatives with high service progress or different partner workloads.
        order=sorted(bucket.values(),key=top,reverse=True)
        if len(order)>limit:
            reps=set()
            eligible_rows=[]
            stash=[]
            for x in order[:limit*3]:
                f=theme(x[1],i,x[3])
                if f not in reps:
                    reps.add(f)
                    eligible_rows.append(x)
                    if len(reps)>=limit//2:break
            order=eligible_rows+order
        left=limit
        for node in order:
            rank,x,t,n,bonus,_,_,curve,delivered,late=node
            prev=done.get(x)
            if prev is not None and (prev[0]>n or prev[0]==n and prev[1]<=t):continue
            done[x]=n,t
            if final and h-t<=24 and n+1>=actual[0] and (x[3-i]in(5,9)or x[3-i]==1 and min(x[4])<=10):
                last=yield_to(k,x,i,style,h-t)
                if last and (n+1,-t-len(last),curve)>actual:
                    actual=n+1,-t-len(last),curve
                    found=node,last
            actions=combined(k,x,i,style,v)
            if not actions:continue
            left-=1
            for y,r,seq,jam in actions:
                at=t+len(seq);total=n+r
                seen=done.get(y)
                if seen is not None and (seen[0]>total or seen[0]==total and seen[1]<=at):continue
                if final and r and total>=actual[0]:
                    earn,last=(r,len(seq))if at<=stop else partial(k,x,i,style,seq,h-t)
                    if earn and (n+earn,-t-last,curve)>actual:
                        actual=n+earn,-t-last,curve
                        found=node,seq[:last]
                x1=progress(k,y)
                x2=stock_value(k,y)if obj not in (1,3)else finished(k,y)
                val=mix*x1+(1.-mix)*x2
                # Accumulated progress and completion times stop partially-filled pots
                # from replacing a nearly-completed delivery at the beam boundary.
                cost=bonus+.0035*jam
                timing=curve+r*max(0,stop-at)
                last=at if r else delivered
                tail=late+len(seq)*(n+val)
                if obj in (2,3):
                    a=total+val-beta*at+gamma*(timing+min(at,stop)*.15*val)-cost
                else:
                    a=total+val-beta*at+gamma*(.68*timing+.32*tail)-cost
                if at>=stop:
                    if actual[0]:continue
                    if obj==2:a+=.19*(total-beta*last) if last else 0.
                    elif obj==3:a+=.29*(total-beta*last) if last else 0.
                    elif obj==4:a+=.45*((total-beta*last) if last else -1.)
                    if a>score:score=a;found=node,seq
                    continue
                dest=pools[max(j+1,at//dt)]
                prior=dest.get(y)
                if not prior or a>prior[0]:dest[y]=(a,y,at,total,cost,node,seq,timing,last,tail)
            if left<=0:break
        pools[j]=None
    return flatten(*found)if found else ()

def play(e,o,old,version):
    k=e.k
    if len(k.pots)!=2 or len(k.goals)!=1 or len(k.onions)!=1 or len(k.plates)!=1 or k.bridge:
        return rivers25.choose(e,o,old)
    if not hasattr(e,'rivers25'):e.rivers25=Log()
    r=e.rivers25;z=encode(k,o);i=e.role
    r.see(k,z,i)
    if not eligible(r,PLANS[version][-1])or r.count>=3:return r.send(e,o,old,None)
    if not r.route:
        seq=route(k,z,i,r.style,min(400-o['step'],PLANS[version][0]+1),version)
        if not seq:r.cool=4;r.active=False;return r.send(e,o,old,None)
        r.commit(k,z,i,seq,48)
    return r.send(e,o,old,r.route.pop()[1])
def trial(e,o,old,etc):
    import submission
    if not hasattr(submission,'routes27'):
        submission.own_prior26=lambda r,y:play(r,y,type(r).prior25,int(etc[0]))
        submission.routes27=True
    return old(e,o)
