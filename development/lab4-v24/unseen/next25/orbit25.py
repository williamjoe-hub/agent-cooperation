"""Infer station preferences separately for each inventory. Search simultaneous jobs."""
from functools import lru_cache
from work13 import area,enact
from dynamics import encode,step,advance17
from cross import routes,intend,predict
from freight24 import layout,targets,path,stock_value,merit
import stagger25 as stagger
import united24
MODE=0
TYPES=(1,3,5,9)
INDEX={h:i for i,h in enumerate(TYPES)}

@lru_cache(32768)
def menu(k,q,v,h,ts,it):
    goals=stagger.choices(k,q,v,h,ts,it)
    pose=tuple(k.first[c][q] if c is not None else 4 for c in goals)
    d=routes(k,q)
    ordinary=tuple(d[c][1] if c is not None else 4 for c in goals)
    rules=tuple(max(-1,intend(k,q,v,h,ts,it,m)) for m in range(3))
    return tuple(4 if b<0 else b for b in rules)+pose+ordinary

@lru_cache(32768)
def reply(k,q,v,h,ts,it,idx):
    b=menu(k,q,v,h,ts,it)[idx]
    if b!=5:return b,k.moves[q][b],v,advance17(ts),it,0
    z,n=step(k,(q,q,v,h,ts,it),5,4)
    return b,q,z[2],z[4],z[5],n

def forecast(k,z,i,profile):
    q,v,h=z[i],z[i+2],z[3-i]
    b=menu(k,q,v,h,z[4],z[5])[profile[INDEX[v]]]
    return 4 if k.moves[q][b]//4==z[1-i]//4 else b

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

class History(stagger.History):
    def __init__(self):
        super().__init__()
        self.acc=[None]*4
        self.scales=[0.]*4
        self.bootstrap=0
        self.moves25=[]
        self.route_key=None
        self.short=0.
        self.samples=0
        self.staggered=False
        self.evidence=0
        self.err25=[0,0,0]
        self.visited={}
        self.level=0
    def track(self,k,z,i):
        old=self.prev
        self.observe(k,z,i)
        if old is None:return
        j=1-i
        q,v,h,ts,it=old[j],old[2+j],old[2+i],old[4],old[5]
        idx=INDEX[v]
        guess=menu(k,q,v,h,ts,it)
        if self.acc[idx] is None:self.acc[idx]=[0.]*len(guess)
        row=self.acc[idx]
        allowed=set()
        actions=tuple(4 if k.moves[q][b]//4==old[i]//4 else b for b in guess)
        for b in set(actions):
            other,_=step(k,old,*((b,self.a)if i else(self.a,b)))
            if z==other:allowed.add(b)
        if allowed:self.evidence+=1
        for p,b in enumerate(actions):
            miss=int(b not in allowed)
            row[p]=.989*row[p]+miss
            if p<3:self.err25[p]+=miss
        self.scales[idx]=.989*self.scales[idx]+1
        self.short=.95*self.short+int(not allowed)
        self.samples+=1
        if old[2:]!=z[2:]:self.visited.clear()
        self.visited[z]=1+self.visited.get(z,0)
    def estimated(self):
        model=[]
        for idx,row in enumerate(self.acc):
            if row is None:model.append(0);continue
            p=row.index(min(row))
            model.append(p)
        frac=sum(min(row)if row else 0 for row in self.acc)/max(1,sum(self.scales))
        return tuple(model),frac

def attempt(k,z,i,r,h):
    if area(k)<0:return
    r.track(k,z,i)
    if not r.active:
        if r.n<17 or h<28 or min(r.err25)<max(4,.175*r.n):return
        r.active=True
    model,err=r.estimated()
    speed=0
    if MODE==1:speed=5
    if MODE==2:speed=7 if err<.28 else 4
    profile=model+(speed,)
    if r.moves25:
        u,a=r.moves25[-1]
        if z!=u and (MODE!=3 or z[i]!=u[i] or z[2:]!=u[2:] or k.moves[z[i]][a]//4==z[1-i]//4):
            r.moves25.clear()
    if r.visited.get(z,0)>2 or r.clash>=2 or r.flat>=23 or r.still>=9 or r.held>=26 or r.short>8.5 or err>.46:
        r.moves25.clear()
        r.level=7
    if r.level:
        r.level-=1
        return local(k,z,i,r,h)
    if not r.moves25:
        seq=search(k,z,i,profile,min(83,h),6,82)
        state=z
        for t,a in enumerate(seq[:14]):
            r.moves25.append((state,a))
            b=4 if speed and t%speed==speed-1 else forecast(k,state,1-i,profile)
            state,_=step(k,state,*((b,a)if i else(a,b)))
        r.moves25.reverse()
    if r.moves25:
        r.goal=None
        r.queue.clear()
        return r.moves25.pop()[1]
    return local(k,z,i,r,h)

def local(k,z,i,r,h):
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    profile=r.profile()
    if r.queue:
        c,a=r.queue.pop()
        if s//4==c and k.moves[s][a]//4!=q//4:return a
        r.queue.clear()
    if r.reconsider or not r.goal or r.steps>=7 or r.still==7 or r.clash==2:
        block=q//4 if r.still>=6 else -1
        items=tuple((c,u)for c,u in it if c!=r.avoided)
        goal=stagger.plan(k,s,q,w,v,ts,items,profile,block,min(83,h),r.goal)
        if goal is None:
            clock=stagger.assign(k,q,v,w,ts,items,profile)
            goal=stagger.fallback(k,s,w,ts,items,clock,block,r)or stagger.fallback(k,s,w,ts,it,clock,-1,r)
        r.goal=goal
        r.reconsider=False
        r.steps=0
    if r.goal is None:return 4
    return stagger.navigate(k,s,q,w,v,ts,it,r,profile,r.goal)

def choose(e,obs,old):
    if not hasattr(e,'orbit25'):e.orbit25=History()
    r=e.orbit25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
