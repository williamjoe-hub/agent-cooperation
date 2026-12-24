"""Reschedule both sides of a split kitchen. Match deposits to pickups on independent clocks."""
from functools import lru_cache
from operator import itemgetter
from swarmteam import walk
from handoff8 import make,consume
from branch15 import Team as Prior
from transfer8 import realized
from dynamics import encode

@lru_cache(32)
def search(k,i,style):
    src=next(s for s,a in k.dist[k.onions[0]].items() if a==1 and s in k.feed)
    dest=next(s for s,a in k.dist[k.bridge[0]].items() if a==1 and s not in k.feed)
    # A reservation can place one item out of order. Unlike separate
    # production-depth beams, each round always completes one receiving trip.
    beam=[(0,0,src,dest,0,0,(),None,None,0)]
    best=(0,0,None)
    width=75 if len(k.bridge)<=5 else 58
    for depth in range(94):
        pool={}
        def push(ta,tb,s,t,left,right,v,w,pick,pending,link,n,j,stamp,slot,plate):
            nonlocal best
            pre,serve,finish,arrive=right
            got=max(tb+len(pre) if depth else 0,stamp+i)
            end=got+len(serve)
            old=w if j else v
            if plate:
                end=max(end,old)+len(finish)
                value=0
            else:value=old+1 if old!=2 else end+20
            if end>400:return
            num=n+plate
            p,q=(v,value) if j else (value,w)
            # Estimate time remaining until the next pick-up and the next
            # issue. Keep alternatives when the faster side changes.
            lead=ta-(7 if pending else 0)
            cost=max(lead+5,end)+.16*(lead+end)+.095*(max(p-end,0)+max(q-end,0))
            cost-=2.3*num
            if style==1:cost+=.21*end+.12*max(0,lead+6-end)
            else:cost+=.18*lead+.13*max(0,end-lead-12)
            key=(s,arrive,min(3,p),min(3,q),pending[:2] if pending else None,lead+6>end)
            if key in pool and pool[key][0]<=cost:return
            keep=tuple((b,h)for b,h in pick if b!=slot and h>ta)
            if got>=ta:keep+=((slot,got),)
            trace=(link,(left,pre,serve,finish,ta,got,end,slot))
            if plate and (num,-end)>best[:2]:best=num,-end,trace
            pool[key]=cost,(ta,end,s,arrive,p,q,keep,pending,trace,num)
        # Expand regular deliveries and visits which consume a buffered item.
        for a,c,s,t,v,w,slots,held,link,n in beam:
            free=dict(slots)
            if held:
                bowl,b,stamp=held
                for j,*op in consume(k,t,b,bowl):
                    if ((w if j else v)>=3)==bowl:
                        push(a,c,s,t,(),op,v,w,slots,None,link,n,j,stamp,b,bowl)
            for bowl in (False,True):
                if bowl and max(v,w)<3 or not bowl and min(v,w)>=3:continue
                for b,left,d,y in make(k,s,bowl):
                    if held and b==held[1]:continue
                    drop=max(a+d,free.get(b,0)+1-i)
                    if drop>=400:continue
                    for j,*op in consume(k,t,b,bowl):
                        if ((w if j else v)>=3)!=bowl:continue
                        push(drop,c,y,t,left,op,v,w,slots,held,link,n,j,drop,b,bowl)
        # Only consider pre-staging when production has room. A two-trip
        # permutation puts a dish close to its stove before the last onion.
        for a,c,s,t,v,w,slots,held,link,n in beam[:12]:
            if not depth or held or a>c+4 or max(v,w)<1 or min(v,w)>=3:continue
            free=dict(slots)
            for early in (False,True):
                if not early and max(v,w)<3:continue
                for b,pre,d,x in make(k,s,early):
                    drop=max(a+d,free.get(b,0)+1-i)
                    if drop>c+12:continue
                    pending=early,b,drop
                    for slot,left,e,y in make(k,x,not early):
                        if slot==b:continue
                        release=max(drop+e,free.get(slot,0)+1-i)
                        if release>c+20:continue
                        for j,*op in consume(k,t,slot,not early):
                            if ((w if j else v)>=3)==early:continue
                            joined=pre+(4,)*(release-drop-e)+left
                            push(release,c,y,t,joined,op,v,w,slots,pending,link,n,j,release,slot,not early)
        if not pool:break
        beam=[v for _,v in sorted(pool.values(),key=itemgetter(0))[:width]]
    seq=[]
    node=best[2]
    while node:
        node,entry=node
        seq.append(entry)
    return tuple(reversed(seq))

def propose(k,z,h,style):
    i=int(z[1] in k.feed)
    plan=search(k,i,style)
    if not plan:return ()
    a,b=[],[]
    for j,(left,pre,serve,finish,ta,got,end,slot)in enumerate(plan):
        if not j:
            route=() if z[2+i]==3 else walk(k,z[i],k.onions[0])[0]
            left=route+left[1:]
            pre=walk(k,z[1-i],slot)[0]
            lag=max(len(route)-1,len(pre)-got)
        a.extend([4]*(ta+lag-len(left)-len(a)))
        a.extend(left)
        b.extend([4]*(got+lag-len(pre)-len(b)))
        b.extend(pre)
        b.extend([4]*(end+lag-len(serve)-len(finish)-len(b)))
        b.extend(serve);b.extend(finish)
    a.extend([4]*(len(b)-len(a)))
    return tuple(zip(b,a)if i else zip(a,b))[:h]

class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        k=self.k
        if t in (2,3) and k and k.bridge and self.start==0 and len(self.actions)>t and len(k.pots)==2 and len(k.onions)==len(k.plates)==len(k.goals)==1:
            z=encode(k,obs)
            i=int(z[1] in k.feed)
            if i==t-2 and z[2+i] in (1,3) and z[3-i]==1 and z[4:]==((23,23),()):
                path=propose(k,z,400-t,1)
                if path and realized(k,z,path,400-t,self.option)>realized(k,z,self.actions[t:],400-t,self.option):
                    self.actions=self.actions[:t]+path
        return super().pair(obs)

