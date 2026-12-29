"""Fit station preferences and path tie-breaks with separate evidence from one episode."""
from functools import lru_cache
from dynamics import step,encode,advance17
from cross import intend,predict,routes
from work13 import area,enact
from freight24 import layout,stock_value
import station24,express25,united24,detour25

TYPES=(1,3,5,9)
INDEX={v:i for i,v in enumerate(TYPES)}
SIZES={1:14,3:6,5:5,9:1}
MODE=0

@lru_cache(16384)
def options(k,q,v,h,tm,it):
    d=k.dist
    def nearest(x):
        return min(x,key=lambda c:d[c][q])
    load=tuple((p,t)for p,t in zip(k.pots,tm)if t>20)
    cooked=tuple((p,t)for p,t in zip(k.pots,tm)if t<=20)
    if v==9:return (nearest(k.goals),)
    if v==3:
        if load:
            return tuple(min(load,key=lambda x:d[x[0]][q]+(x[1]-21)*a+b*k.pot_cost[x[0]])[0]for a,b in ((0,0),(5,0),(7,1.5),(2,0),(0,1),(20,0)))
        fallback=nearest([c for c in k.counters if c not in dict(it)]) if len(it)<len(k.counters)else None
        return (fallback,)*6
    if v==5:
        if cooked:
            return tuple(min(cooked,key=lambda x:d[x[0]][q]+x[1]*a+b*max(0,1+x[1]-d[x[0]][q]))[0]for a,b in ((.2,0),(0,0),(.1,1),(.7,0),(3,0)))
        return (None,)*5
    veg=nearest(k.onions+tuple(c for c,w in it if w==3))
    dish=nearest(k.plates+tuple(c for c,w in it if w==5))
    salad=tuple(c for c,w in it if w==9)
    if salad:return (nearest(salad),)*14
    if not cooked:return (veg,)*14
    if not load:return (dish,)*14
    p,t=min(cooked,key=lambda x:x[1])
    eta=d[dish][q]+k.link[dish,p]
    diff=d[dish][q]-d[veg][q]
    due=(True,t<=eta+2,t<=eta-2,t<=1,t<=10,diff<4,diff<8,False,t<=eta+6,diff<0,t<=6,t<=eta+2,True,t<=17)
    return tuple(dish if okay and(h!=5 or z>=11)else veg for z,okay in enumerate(due))

@lru_cache(8192)
def navs(k,q,c):
    if c is None:return (4,4,4,4)
    a=k.first[c][q]
    b=routes(k,q)[c][1]
    if a==b:return (a,b,a,b)
    return a,b,min(a,b),max(a,b)

@lru_cache(32768)
def menu(k,q,v,h,ts,it):
    rule=tuple(max(0,a) if a>=0 else 4 for a in (intend(k,q,v,h,ts,it,m)for m in range(3)))
    choices=tuple(navs(k,q,c)for c in options(k,q,v,h,ts,it))
    return rule+tuple(a for group in zip(*choices)for a in group)

@lru_cache(32768)
def reply(k,q,v,h,ts,it,idx):
    b=menu(k,q,v,h,ts,it)[idx]
    if b!=5:return b,k.moves[q][b],v,advance17(ts),it,0
    z,r=step(k,(q,q,v,h,ts,it),5,4)
    return b,q,z[2],z[4],z[5],r

class History:
    def __init__(self):
        self.z=None
        self.a=4
        self.n=0
        self.costs={h:[0.]*(3+n*4)for h,n in SIZES.items()}
        self.count=[0.]*4
        self.rule=[0]*3
        self.sequence=[]
        self.model=[0]*4
        self.short=0.
        self.active=False
        self.events=0
        self.stalls=0
        self.visits={}
        self.bias=0
        self.unfit=0
        self.profile=None
        self.escape=detour25.History()
        self.target=None
        self.defer=0
    def see(self,k,z,i):
        old=self.z
        self.z=z
        e=self.escape;e.a=self.a;e.observe(k,z,i)
        if old is None:return
        self.n+=1
        j=1-i
        q,v,h,ts,it=old[j],old[2+j],old[2+i],old[4],old[5]
        scores=self.costs[v]
        inv=INDEX[v]
        options=menu(k,q,v,h,ts,it)
        occ=[int(u//4==old[i]//4)for u in k.moves[q]]
        losses=[None]*6
        event=v!=z[2+j]
        self.events+=event
        gain=2.5 if event else 1.
        for b in set(options):
            action=4 if occ[b] else b
            end,_=step(k,old,*((action,self.a)if i else(self.a,action)))
            if end==z:losses[b]=0.
            elif occ[b] and step(k,old,*((b,self.a)if i else(self.a,b)))[0]==z:losses[b]=.2
            else:losses[b]=gain
        best=min(x for x in losses if x is not None)
        self.unfit+=int(best>=1)
        for x,b in enumerate(options):
            scores[x]=scores[x]*.994+losses[b]
            if x<3:self.rule[x]+=int(losses[b]>=1)
        self.short=.90*self.short+int(best>=1)
        self.count[inv]=self.count[inv]*.994+gain
        if old[2:]!=z[2:]:
            self.visits.clear()
        self.visits[z]=self.visits.get(z,0)+1
    def estimate(self):
        costs=[]
        for t in range(4):
            losses=0.
            selected=[]
            for h in TYPES:
                n=SIZES[h]
                row=self.costs[h]
                base=3+t*n
                r=min(row[base:base+n])
                idx=row.index(r,base,base+n)
                m=min(row[:3])
                if m+.35<r:idx=row.index(m);r=m
                losses+=r
                selected.append(idx)
            costs.append((losses,tuple(selected)))
        l,model=min(costs,key=lambda x:x[0])
        return model,l/max(1,sum(self.count))

def forecast(k,z,i,profile):
    q,v,h=z[i],z[i+2],z[3-i]
    b=menu(k,q,v,h,z[4],z[5])[profile[INDEX[v]]]
    return 4 if k.moves[q][b]//4==z[1-i]//4 else b

def local(k,z,i,r,left):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    e=r.escape
    x,y=s//4,q//4
    a=e.next(k,x,y)
    if a is not None:return a
    if k.ring and e.dry>=21 and e.err>=2 and e.ours>=13:
        leg=detour25.travel(k,s,h,v,ts,it,y,e.their)
        if not leg:leg=detour25.around(k,s,y,len(k.floor)-2)
        if leg:
            e.add(k,s,leg)
            e.err=0
            return e.next(k,x,y)
    block=y if e.same>=3 or r.visits[z]>1 else -1
    job=station24.suggest(k,s,h,ts,it,block,r.target,None)
    if job is None:job=station24.suggest(k,s,h,ts,it,-1,r.target,None)
    if job:
        r.target,route=job
        return route[0]
    return 4

def attempt(k,z,i,r,left):
    if area(k)not in (0,1):return
    r.see(k,z,i)
    if not r.active:
        if r.n<22 or left<52 or not r.events or min(r.rule)<max(4,.165*r.n):return
        r.active=True
    e=r.escape
    if r.sequence and r.sequence[-1][0]!=z:r.sequence.clear()
    if r.visits[z]>=3 or e.same>=8 or e.err>=3 or e.dry>=26 or r.short>=6:
        r.sequence.clear()
        r.defer=4
    if r.defer or e.path:
        r.defer=max(0,r.defer-1)
        return local(k,z,i,r,left)
    if not r.sequence:
        model,err=r.estimate()
        delay=(0,5,7,4,5,6,0,5)[MODE]
        if MODE==4:delay=0 if err<.105 else 6 if err<.17 else 4
        if MODE==6:delay=5 if r.short>1.8 else 0
        profile=model+(delay,)
        r.profile=profile
        seq=search(k,z,i,profile,min(89,left),6,88)
        state=z
        for t,a in enumerate(seq[:13]):
            r.sequence.append((state,a))
            b=4 if delay and t%delay==delay-1 else forecast(k,state,1-i,profile)
            state,_=step(k,state,*((b,a)if i else(a,b)))
        r.sequence.reverse()
    if r.sequence:
        r.target=None
        return r.sequence.pop()[1]
    return local(k,z,i,r,left)

def choose(e,obs,old):
    express25.enable(e)
    if not hasattr(e,'market25'):e.market25=History()
    r=e.market25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

from freight24 import targets,path
@lru_cache(16384)
def expand(k,z,i,profile):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    grid=layout(k)
    sites=targets(k,s,h,v,ts,it)
    if h==1 and min(ts)==21 and k.plates[0] not in sites and v!=5:sites+=k.plates
    if h==5 and min(ts)>20 and v==3:
        sites+=tuple(p for p,t in zip(k.pots,ts)if t==21 and p not in sites)
    here=s//4+(-k.w,k.w,1,-1)[s%4]
    if len(sites)>1 and here in k.counters:sites=tuple(c for c in sites if c!=here)
    if not sites:return ()
    faces=[(c,f,mask)for c in sites for f,mask in grid.faces[c]]
    maxlen=max(k.dist[c][s]for c in sites)+6
    if k.ring:maxlen=max(maxlen,len(k.floor)+2)
    if h==5:maxlen=max(maxlen,min(ts)+5)
    maxlen=min(28,maxlen)
    previous=0
    bits=1<<(s//4)
    chosen=[]
    earned=0;delay=0
    history=[]
    period=profile[4]
    for t in range(maxlen):
        wait=period and t%period==period-1
        if not wait:
            b,nq,nv,nt,ni,r=reply(k,q,v,h,ts,it,profile[INDEX[v]])
            wait=not bits&~(1<<(nq//4))
            if wait:delay+=1
        if wait:
            b,nq,nv,nt,ni,r=4,q,v,advance17(ts),it,0
        blocked=1<<(nq//4)
        live=bits&~blocked
        faced=previous&bits
        for slot in faces[:]:
            c,f,m=slot
            if not(m&faced or not t and f==s):continue
            if m&blocked and q//4==nq//4:continue
            their=4 if m&blocked else b
            now=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
            end,n=step(k,now,*((their,5)if i else(5,their)))
            if end[i+2]!=h:
                seq=path(grid,history,f)
                chosen.append((end,earned+n,seq,delay+int(their!=b)))
                faces.remove(slot)
            elif c not in k.pots or h==3 and ts[k.pots.index(c)]>10:
                faces.remove(slot)
        if not faces:break
        history.append(live)
        previous=live
        bits=(live|(live<<1)|(live>>1)|(live<<k.w)|(live>>k.w))&grid.floor&~blocked
        q,v,ts,it=nq,nv,nt,ni
        earned+=r
    return tuple(chosen)

@lru_cache(1536)
def search(k,z,i,profile,left,width,cap):
    rate=layout(k).mean*(1.06 if profile[4]==0 else 1.15)
    horizon=min(cap,left)
    pools=[{}for _ in range(horizon+2)]
    pools[0][z]=(0,0,(),0.)
    seen={}
    best=-1e9;route=()
    served=(0,-999)
    for idx,pool in enumerate(pools):
        if not pool:continue
        for state,(_,n,old,bonus)in sorted(pool.items(),key=lambda p:-p[1][0])[:width]:
            t=len(old)
            if seen.get((state,n),999)<t:continue
            base=stock_value(k,state)
            for end,r,seq,delay in expand(k,state,i,profile):
                dt=t+len(seq);total=n+r
                if seen.get((end,total),999)<=dt:continue
                seen[end,total]=dt
                value=stock_value(k,end)
                extra=bonus+.0035*(horizon-dt)*(r+value-base)-.012*delay
                rank=total+value+extra-dt/rate
                if horizon==left and dt<=left and r and (total,-dt)>served:
                    served=(total,-dt)
                    route=old+seq
                if dt>=horizon:
                    if horizon==left and served[0]:continue
                    if rank>best:
                        best,route=rank,old+seq
                else:
                    dest=pools[max(idx+1,dt//6)]
                    if end not in dest or rank>dest[end][0]:
                        dest[end]=rank,total,old+seq,extra
        pools[idx]=None
    return route


