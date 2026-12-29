"""Time jobs independently for the two cooks, then negotiate the next aisle."""
from functools import lru_cache
from dynamics import encode,step
from cross import predict
from robust import journeys
from work13 import area,enact
import united24
MODE=0

def age(ts,d):
    a,b=ts
    return a if a>20 else max(0,a-d), b if b>20 else max(0,b-d)

@lru_cache(32768)
def choices(k,q,v,h,ts,it):
    """Possible partner goals in increasing order of timing conservatism."""
    d=k.dist
    empty=[(p,t)for p,t in zip(k.pots,ts)if t>20]
    hot=[(p,t)for p,t in zip(k.pots,ts)if t<=20]
    near=lambda sites:min(sites,key=lambda c:d[c][q],default=None)
    if v==9:return (near(k.goals),)
    if v==3:
        if empty:
            return tuple(min(empty,key=lambda x:d[x[0]][q]+a*(x[1]-21)+b*k.pot_cost[x[0]])[0]for a,b in ((2,0),(0,0),(6,0),(4,.9),(1,2)))
        return (None,)*5
    if v==5:
        if hot:return tuple(min(hot,key=lambda x:d[x[0]][q]+a*x[1])[0]for a in (.18,.0,.8,4))
        return (None,)*4
    ready=near(c for c,w in it if w==9)
    if ready is not None:return (ready,)*9
    onion=near(k.onions+tuple(c for c,w in it if w==3))
    plate=near(k.plates+tuple(c for c,w in it if w==5))
    if not hot:return (onion,)*9
    if not empty:return (plate,)*9
    p,t=min(hot,key=lambda x:x[1])
    eta=d[plate][q]+k.link[plate,p]
    due=(t<=eta+2,True,t<=1,t<=9,t<=eta-2,d[plate][q]<d[onion][q]+4,d[plate][q]<d[onion][q]+9,False,True)
    return tuple(plate if ok and (h!=5 or idx==8)else onion for idx,ok in enumerate(due))

@lru_cache(16384)
def walk(k,s,c,block):
    return tuple((len(path),x,path)for x,path in journeys(k,s,block).get(c,()))

@lru_cache(128)
def geo(k):
    a=[min(k.link[p,o]+k.link[o,p] for o in k.onions)for p in k.pots]
    b=[min(k.link[p,x]+k.link[x,p]for x in k.plates)+min(k.link[p,x]for x in k.goals)for p in k.pots]
    longest=min(3*x+y+5 for x,y in zip(a,b))
    unit=max(36,min(94,longest))
    onion=max(.115,min(.225,min(a)/unit))
    return unit,onion

@lru_cache(32768)
def stock(k,s,h,ts,it):
    unit,veg=geo(k)
    value=0
    for t in ts:
        if t>20:value+=veg*(23-t)
        else:value+=3*veg+.08+.08*(20-t)/20
    if h==9:value+=.99-min(.24,min(k.dist[c][s]for c in k.goals)/unit)
    elif h==3:value+=.52*veg
    elif h==5 and min(ts)<=20:value+=.084
    else:value+=max(0,.064-.009*min(k.dist[c][s]for c in k.onions+k.plates))
    value+=sum(.73 if a==9 else .025 for _,a in it)
    return value

def where(k,q,v,h,ts,it,profile):
    return choices(k,q,v,h,ts,it)[profile[0 if v==1 else 1 if v==3 else 2 if v==5 else 3]]

@lru_cache(16384)
def assign(k,q,v,h,ts,it,profile):
    pace=profile[-1]
    if not pace:return (q,v,None,1000)
    c=where(k,q,v,h,ts,it,profile)
    if c is None:return (q,v,None,6)
    dt,f,_=min(walk(k,q,c,-1))
    dt=max(dt,round(dt*pace*.25))
    if v==5 and c in k.pots:dt=max(dt,ts[k.pots.index(c)]+1)
    return f,v,c,dt

def interact(k,c,h,ts,it):
    if c in k.pots:
        j=k.pots.index(c)
        if h==3 and ts[j]>20:t=19 if ts[j]==21 else ts[j]-1
        elif h==5 and ts[j]==0:t=23
        else:return
        pots=(ts[0],t)if j else(t,ts[1])
        return 9 if h==5 else 1,pots,it,0
    if h==1:
        if c in k.onions:return 3,ts,it,0
        if c in k.plates:return 5,ts,it,0
        if c in k.counters:
            loose=dict(it)
            v=loose.pop(c,None)
            if v is not None:return v,ts,tuple(sorted(loose.items())),0
    elif c in k.goals and h==9:return 1,ts,it,1
    elif c in k.counters and c not in dict(it):
        return 1,ts,tuple(sorted(it+((c,h),))),0

@lru_cache(32768)
def advance(k,clock,h,ts,it,profile,dt):
    total=0
    f,v,c,rem=clock
    while rem<=dt:
        ts=age(ts,rem)
        dt-=rem
        if c is not None:
            result=interact(k,c,v,ts,it)
            if result is not None:
                v,ts,it,r=result
                total+=r
        f,v,c,rem=assign(k,f,v,h,ts,it,profile)
    return (f,v,c,rem-dt),age(ts,dt),it,total

def useful(k,s,h,ts,it,clock,block):
    q,v,other,rem=clock
    mn,mx=min(ts),max(ts)
    loads=tuple(p for p,t in zip(k.pots,ts)if t>20)
    food=tuple(p for p,t in zip(k.pots,ts)if t<=20)
    if h==9:sites=k.goals
    elif h==3:sites=loads
    elif h==5:sites=food
    else:
        sites=k.onions if loads else ()
        if mx<=20 or mn<=20 and (v!=5 or rem>25) or mn==21 and v==3 and rem<15:
            sites+=k.plates
        sites+=tuple(c for c,w in it if w==9 or w==3 and loads or w==5 and food)
    if h in (3,5) and (not sites or len(sites)==1 and sites[0]==other and (h==5 or ts[k.pots.index(other)]==21)):
        shelf=min((c for c in k.counters if c not in dict(it) and walk(k,s,c,block)),key=lambda c:k.dist[c][s],default=None)
        if shelf is not None:sites+=(shelf,)
    return sites

@lru_cache(24576)
def extend(k,s,h,ts,it,clock,profile,block):
    opts=[]
    for c in useful(k,s,h,ts,it,clock,block):
        for dt,f,_ in walk(k,s,c,block):
            if h==5 and c in k.pots:dt=max(dt,ts[k.pots.index(c)]+1)
            nxt,tt,loose,r=advance(k,clock,h,ts,it,profile,dt)
            move=interact(k,c,h,tt,loose)
            if move is None:continue
            w,tt,loose,u=move
            opts.append((dt,(f,w,tt,loose,nxt),r+u,(c,f)))
    return tuple(opts)

def merit(k,state):
    s,h,ts,it,clock=state
    _,v,c,rem=clock
    z=stock(k,s,h,ts,it)
    if rem<100 and c is not None:
        z+=max(0,.12-.009*rem)
        if v==9:z+=.82
        elif v==3:z+=.06
        elif v==5:z+=.04
    return z

@lru_cache(4096)
def plan(k,s,q,h,v,ts,it,profile,block,left,prior):
    clock=assign(k,q,v,h,ts,it,profile)
    state=(s,h,ts,it,clock)
    unit=geo(k)[0]
    pace=profile[-1]
    rate=unit/(1.+(3.5/pace if pace else 0))
    horizon=min(left,82)
    endgame=left<=82
    width=8
    pools=[{}for _ in range(horizon//5+10)]
    pools[0][state]=(0,0,0,None,0.)
    best=-1e9
    choice=None
    endbest=(0,-999)
    closing=None
    seen={}
    for slot,pool in enumerate(pools):
        if not pool:continue
        for st,(_,t,n,root,bonus)in sorted(pool.items(),key=lambda u:-u[1][0])[:width]:
            if seen.get((st,n),999)<t:continue
            val=merit(k,st)
            expands=extend(k,*st,profile,block)
            for duration,nxt,r,target in expands:
                dt=t+duration
                nr=n+r
                first=root or target
                if seen.get((nxt,nr),999)<=dt:continue
                seen[nxt,nr]=dt
                value=merit(k,nxt)
                extra=bonus+.0038*(horizon-dt)*(r+value-val)
                if not root and prior==target:extra+=.058
                rank=nr+value+extra-dt/rate
                if endgame and dt<=left and r and (nr,-dt)>endbest:
                    endbest=(nr,-dt);closing=first
                if dt>=horizon:
                    if rank>best:best,choice=rank,first
                else:
                    idx=max(slot+1,dt//5)
                    if idx>=len(pools):continue
                    row=pools[idx]
                    if nxt not in row or rank>row[nxt][0]:row[nxt]=rank,dt,nr,first,extra
            if root and not expands and best< -1e8:
                choice=root
        pools[slot]=None
    return closing or choice

class History:
    def __init__(self):
        self.prev=None
        self.a=4
        self.n=self.hand=self.still=self.clash=self.held=self.flat=self.ready=0
        self.err=[0]*3
        self.costs={1:[0.]*9,3:[0.]*5,5:[0.]*4,9:[0.]}
        self.moves=self.success=self.acted=0
        self.delay=0
        self.active=False
        self.goal=None
        self.reconsider=True
        self.pair={}
        self.queue=[]
        self.steps=0
        self.substitute=None
        self.avoided=None
        self.failed=False
    def observe(self,k,z,i):
        o=self.prev;self.prev=z
        if o is None:return
        self.n+=1
        j=1-i
        s,q,h,v,ts,it=o[i],o[j],o[i+2],o[j+2],o[4],o[5]
        p=z[j]
        w=z[j+2]
        if not self.active:
            for typ in range(3):
                b=predict(k,o,j,typ)
                end,_=step(k,o,*((b,self.a)if i else(self.a,b)))
                self.err[typ]+=int(z!=end)
        self.hand=self.hand+1 if z[i+2]==h else 0
        self.held=self.held+1 if w==v else 0
        self.still=self.still+1 if p//4==q//4 else 0
        self.flat=self.flat+1 if ts==z[4] else 0
        self.ready=self.ready+1 if min(z[4])==0 else 0
        want=k.moves[s][self.a]//4
        self.mutual=want!=z[i]//4 and want!=q//4
        self.clash=self.clash+1 if want!=z[i]//4 else 0
        if w!=v or z[i+2]!=h:
            self.queue.clear()
            self.reconsider=True
            self.pair.clear()
            self.failed=False
            if w!=v:
                self.acted+=1
                if v==3 and ts!=z[4] or v==5 and w==9 or v==9:self.success+=1
            if z[i+2]!=h:
                self.goal=None
                if h==1:self.avoided=None
                elif self.a==5 and it!=z[5] and z[i+2]==1:
                    self.avoided=s//4+(-k.w,k.w,1,-1)[s%4]
        key=(z[i]//4,p//4)
        self.pair[key]=1+self.pair.get(key,0)
        self.reps=self.pair[key]
        if q!=p or w!=v:
            possible=choices(k,q,v,h,ts,it)
            costs=self.costs[v]
            for x,c in enumerate(possible):
                if c is None:continue
                d=k.dist[c]
                if v!=w:loss=-2.8 if d[q]==1 else 1.4
                elif d[p]<d[q]:loss=-.7
                elif d[p]>d[q]:loss=.9
                else:loss=.12
                costs[x]=.985*costs[x]+loss
        self.moves+=int(q!=p or w!=v)
        self.delay=max(0,self.delay-1)
        self.steps+=1
    def profile(self):
        style=tuple(self.costs[h].index(min(self.costs[h]))for h in (1,3,5,9))
        if self.still>=9 or self.held>=24 or self.n>=42 and self.acted<.036*self.n:pace=0
        elif self.moves<.57*self.n or self.acted<.065*self.n:pace=8
        elif self.moves<.8*self.n or self.acted<.105*self.n:pace=6
        else:pace=5
        if MODE==1:pace=0
        if MODE==2 and pace:pace=5
        return style+(pace,)

def best_route(k,s,target,block,exact=True):
    c,f=target
    return min(walk(k,s,c,block),key=lambda x:x[0]+(x[1]!=f)*(8 if exact else 2),default=None)

def fallback(k,s,h,ts,it,clock,block,r):
    options=[]
    for c in useful(k,s,h,ts,it,clock,block):
        for d,f,_ in walk(k,s,c,block):
            cost=d
            if c in k.pots:
                t=ts[k.pots.index(c)]
                if h==5:cost=max(d,t+1)+.5*min(k.dist[g][f]for g in k.goals)
                elif h==3:cost+=3*(t-21)
            elif h==1:
                if c in k.plates:cost-=8
                if dict(it).get(c)==9:cost-=35
                if c==r.avoided:cost+=20
            if h!=1 and c in k.counters:cost+=25
            options.append((cost,c,f))
    if options:return min(options)[1:]

def take_cover(k,s,q,course,c,r):
    # Step out of an oncoming route. A dead-end alcove can be enough.
    y=q//4
    pending=[(s,())]
    seen={s//4,y}
    outs=[]
    for u,path in pending:
        if len(path)>7:break
        if path and u//4 not in course:
            outs.append((len(path)+.12*k.dist[c][u],path))
            continue
        for a,x in enumerate(k.moves[u][:4]):
            if x//4 in seen:continue
            seen.add(x//4)
            pending.append((x,path+((u//4,a),)))
    if not outs:return
    path=min(outs)[1]
    r.queue.extend(reversed(path[1:]))
    return path[0][1]

def navigate(k,s,q,h,v,ts,it,r,profile,target):
    c,f=target
    route=best_route(k,s,target,-1)
    if not route:return 4
    cost,x,seq=route
    a=seq[0]
    if a==5:
        if h==5 and c in k.pots and ts[k.pots.index(c)]>0:return 4
        return a
    dest=k.moves[s][a]//4
    other=q//4
    goal=where(k,q,v,h,ts,it,profile)
    course=[other]
    if goal is not None:
        u=q
        for b in min(walk(k,q,goal,-1))[2][:9]:
            u=k.moves[u][b]
            if u//4!=course[-1]:course.append(u//4)
    head=course[min(len(course)-1,1)]
    conflict=dest in (other,head) or r.clash or r.still>=4 and len(seq)>1
    if not conflict:return a
    if dest==head and head!=other and s//4!=head and dest!=s//4 and r.still<3 and r.reps<=2:return 4
    free=best_route(k,s,target,other,False)
    if free and (free[0]<=cost+2 or r.still>=5 or r.clash>=2 or r.reps>=4):
        b=free[2][0]
        if k.moves[s][b]//4!=head or r.still>=3:return b
    if dest==other or r.clash>=1:
        if r.mutual and r.clash<=2:return 4
        if r.still<=5 and s//4 in course[1:4] or r.clash>=3 or r.reps>=4:
            release=take_cover(k,s,q,course,c,r)
            if release is not None:return release
    return a

def attempt(k,z,i,r,left):
    if area(k)<0:return
    r.observe(k,z,i)
    if not r.active:
        if r.n<16 or left<=28:return
        err=min(r.err)/r.n
        if err<.18 and r.flat<32:return
        r.active=True
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    profile=r.profile()
    if r.queue:
        cell,a=r.queue.pop()
        if s//4==cell and k.moves[s][a]//4!=q//4:return a
        r.queue.clear()
    if r.reconsider or not r.goal or r.steps>=8 or r.still==7 or r.clash==2 or r.reps==4:
        block=q//4 if r.still>=6 else -1
        if r.avoided is not None:items=tuple((c,w)for c,w in it if c!=r.avoided)
        else:items=it
        goal=plan(k,s,q,h,v,ts,items,profile,block,min(83,left),r.goal)
        if goal is None:
            clock=assign(k,q,v,h,ts,items,profile)
            goal=fallback(k,s,h,ts,items,clock,block,r)
            if goal is None:goal=fallback(k,s,h,ts,it,clock,-1,r)
        r.goal=goal
        r.reconsider=False
        r.steps=0
    if r.goal is not None:return navigate(k,s,q,h,v,ts,it,r,profile,r.goal)
    return 4

def choose(e,obs,old):
    if not hasattr(e,'stagger25'):e.stagger25=History()
    r=e.stagger25
    u=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if u is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,u)
    return r.a
