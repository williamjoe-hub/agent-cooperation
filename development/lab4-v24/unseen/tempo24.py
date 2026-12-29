"""Space-time routes conditioned on a predictable partner in a connected kitchen."""
from functools import lru_cache
from dynamics import encode,step,advance17
from cross import intend,predict,Cross
from work13 import area,enact

MODE=0
class Layout:
    def __init__(self,k):
        self.floor=sum(1<<x for x in k.floor)
        self.faces={c:tuple((x,1<<(x//4)) for x,a in k.first[c].items() if a==5) for c in k.first}
        self.back={x:tuple((1<<(y//4),y//4,a^1)for a,y in enumerate(k.moves[4*x][:4])if y//4!=x) for x in k.floor}
        self.passable={}
        for value,src,tgt in [(3,k.onions,k.pots),(5,k.plates,k.pots),(9,k.pots,k.goals)]:
            gain={}
            for c in k.counters:
                if len(self.faces[c])<2:continue
                for p in src:
                    for q in tgt:
                        benefit=k.link[p,q]-k.link[p,c]-k.link[c,q]
                        if benefit>0:
                            gain[c]=max(gain.get(c,0),benefit)
            self.passable[value]=tuple(sorted(gain,key=lambda c:-gain[c]))
        self.service={p:min(k.link[p,g] for g in k.goals)for p in k.pots}
        self.work={p:min(k.link[p,o]+k.link[o,p] for o in k.onions)for p in k.pots}
        self.mean=min(44,max(17,min(0.5*(3*self.work[p]+self.service[p]+min(k.link[b,p] for b in k.plates)+min(k.link[g,o]for g in k.goals for o in k.onions)) for p in k.pots)))
layout=lru_cache(24)(Layout)

@lru_cache(32768)
def partner(k,q,v,h,t,it,sty):
    a=intend(k,q,v,h,t,it,sty)
    if a<0:a=4
    if a!=5:return a,k.moves[q][a],v,advance17(t),it,0
    z,r=step(k,(q,q,v,h,t,it),5,4)
    return a,z[0],z[2],z[4],z[5],r

def path(grid,hist,f):
    if not hist:return (5,)
    moves=[5,f%4]
    x=f//4
    for bits in reversed(hist[:-1]):
        if bits&(1<<x):
            moves.append(4)
            continue
        for mask,y,a in grid.back[x]:
            if mask&bits:
                moves.append(a)
                x=y
                break
        else:
            moves.append(4)
    return tuple(reversed(moves))

@lru_cache(8192)
def handoffs(k,s,h):
    d=k.dist
    grid=layout(k)
    end=k.goals if h==9 else k.pots
    near=lambda c:d[c][s]+min(k.link[c,t] for t in end)
    return tuple(sorted(grid.passable[h],key=near)[:2])

def targets(k,s,q,h,v,ts,it,extra):
    mn,mx=min(ts),max(ts)
    if h==1:
        sites=k.onions
        if mn<=20 or mn==21 and v==3:sites+=k.plates
        if it:
            sites+=tuple(c for c,w in it if w!=5 or mn<=21)
        return sites
    if h==9:sites=k.goals
    elif h==3:sites=tuple(p for p,t in zip(k.pots,ts)if t>20 or t<=10 and v in (1,5))
    else:sites=tuple(p for p,t in zip(k.pots,ts)if t<=20 or t==21 and v==3)
    if extra and len(it)<2 and (v in (1,9,3) or extra==2):
        for c in handoffs(k,s,h):
            if c not in dict(it):sites+=(c,)
    if not sites or h in (3,5) and (h==3 and mn<=20 and mx<=21 and v==3 or h==5 and v==5):
        c=min((c for c in k.counters if c not in dict(it)),key=lambda c:k.dist[c][s],default=None)
        if c is not None:sites+=(c,)
    return sites

@lru_cache(24576)
def expand(k,i,z,style,extra):
    j=1-i
    s,q,h,v,ts,it=z[i],z[j],z[i+2],z[2+j],z[4],z[5]
    geo=layout(k)
    sites=targets(k,s,q,h,v,ts,it,2)
    legacy=Cross.options17(k,i,True,z)
    sites+=tuple(c for c in legacy if c not in sites)
    # Avoid an immediate reversal of the previous counter interaction.
    face=s//4+(-k.w,k.w,1,-1)[s%4]
    if face in k.counters and len(sites)>1:sites=tuple(c for c in sites if c!=face)
    if extra==2:sites=tuple(c for c in sites if c in legacy) or tuple(legacy)
    cand=[(c,f,b) for c in sites for f,b in geo.faces[c]]
    if not cand:return ()
    limit=max(k.dist[c][s] for c in sites)+4
    if h==5:limit=max(limit,min(24,min(ts)+5))
    if h==3 and max(ts)<=20:limit=max(limit,min(24,min(ts)+4))
    limit=min(limit,26)
    previous=0;bits=1<<(s//4);hist=[]
    earned=0;w=k.w;out=[];delay=0
    for tick in range(limit):
        a,qn,vn,tn,inn,r=partner(k,q,v,h,ts,it,style)
        nextcell=1<<(qn//4)
        live=bits & ~nextcell
        if not live:
            a=4;qn=q;vn=v;tn=advance17(ts);inn=it;r=0
            delay+=1
            nextcell=1<<(qn//4)
            live=bits
        faceable=previous & bits
        if tick==0 or faceable:
            for target in cand[:]:
                c,f,b=target
                if not (faceable&b or not tick and s==f):continue
                if b&nextcell:
                    if qn//4==q//4:continue
                    act=4
                else:act=a
                base=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
                end,r0=step(k,base,*((act,5)if i else(5,act)))
                if end[2+i]!=h:
                    moves=path(geo,hist,f)
                    out.append((end,earned+r0,moves,delay+(act!=a)))
                    cand.remove(target)
                elif c not in k.pots or h==3 and ts[k.pots.index(c)]>10:
                    cand.remove(target)
        if not cand:break
        hist.append(live)
        previous=live
        bits=(live|(live<<1)|(live>>1)|(live<<w)|(live>>w))&geo.floor&~nextcell
        q,v,ts,it=qn,vn,tn,inn
        earned+=r
    if extra:
        used={x[0] for x in out}
        for c in sites:
            if extra==3 and c in k.counters:continue
            if extra==4 and not any(x[0][i]//4+c*0 == f//4 for f,b in geo.faces[c] for x in out):continue
            end,n,leg,hits=Cross.expansion(k,i,style,True,z,c,22)
            if end[2+i]==h or end in used:continue
            out.append((end,n,tuple(a for _,a in leg),0))
    return tuple(out)

import numpy as np
POT=tuple(.56+.008*(20-j) for j in range(21))+(.36,.18,0.)
HAND={1:0.,3:.08,5:.052,9:.84}
@lru_cache(16384)
def merit(z):
    return POT[z[4][0]]+POT[z[4][1]]+HAND[z[2]]+HAND[z[3]]+sum(.64 if h==9 else .024 for c,h in z[5])

PROFILES=[
    (96,11,1,.0035),
    (90,8,0,.0035),
    (90,12,2,.003),
    (90,9,3,.0035),
    (152,9,1,.002),
    (108,14,1,.004),
]
@lru_cache(1024)
def solve(k,i,z,sty,left,mode):
    cap,width,extra,pref=PROFILES[mode]
    horizon=min(cap,left)
    cost=.86/layout(k).mean
    grid=[{} for _ in range(horizon+1)]
    grid[0][z]=(0.,0,(),0.)
    best=-1e9;chosen=();success=(0,-1000)
    seen={(z,0):0}
    for d,bin in enumerate(grid):
        if not bin:continue
        for state,(_,count,old,bonus) in sorted(bin.items(), key=lambda p:-p[1][0])[:width]:
            if seen.get((state,count),999)<len(old):continue
            seen[state,count]=len(old)
            val=merit(state)
            for end,n,seq,delay in shifts(k,i,state,sty,extra):
                t=len(old)+len(seq)
                total=n+count
                if seen.get((end,total),999)<=t:continue
                if t>horizon+20:continue
                if t<=left and n and (total,-t)>success:
                    success=(total,-t)
                    if horizon==left:chosen=old+seq
                value=merit(end)
                adv=bonus+pref*(horizon-t)*(n+value-val)-.008*delay
                score=total+value+adv-t*cost
                if t>=horizon:
                    if horizon==left and success[0]:continue
                    if score>best:best=score;chosen=old+seq
                    continue
                idx=max(d+1,t//5)
                if idx>=len(grid):continue
                dest=grid[idx]
                if end not in dest or dest[end][0]<score:
                    dest[end]=score,total,old+seq,adv
        grid[d]=None
    return chosen

@lru_cache(12288)
def shifts(k,i,z,sty,extra):
    original=expand(k,i,z,sty,extra)
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    gap=abs(s//4%k.w-q//4%k.w)+abs(s//4//k.w-q//4//k.w)
    if gap>4 and h!=5 and v not in (5,9) and min(ts)>2:return original
    b=predict(k,z,1-i,sty)
    u,r=step(k,z,*((b,4)if i else(4,b)))
    if u==z:return original
    keep={a[0]:a for a in original}
    for end,n,leg,cost in expand(k,i,u,sty,extra):
        old=keep.get(end)
        if old and old[1]>=n+r and len(old[2])<=len(leg)+1:continue
        keep[end]=(end,n+r,(4,)+leg,cost)
    return tuple(keep.values())

def opening(k,i):
    o=k.onions[0]
    start=min(x for x,d in k.dist[o].items()if d==1)
    seeds=[]
    for a,q in enumerate(k.moves[start][:4]):
        if q//4==start//4:continue
        q=q//4*4+(a^1)
        seeds.append((start,q,3,1,(23,23),()))
        seeds.append((q,start,1,3,(23,23),()))
    return seeds

@lru_cache(6)
def closure(k,i,sty,cap,store):
    states=opening(k,i)
    lookup={z:n for n,z in enumerate(states)}
    arcs=[];ptr=[]
    for n,z in enumerate(states):
        ptr.append(len(arcs))
        for child,r,seq,d in expand(k,i,z,sty,1):
            if len(child[5])>store:continue
            t=lookup.get(child)
            if t is None:
                if len(states)>=cap:continue
                t=lookup[child]=len(states)
                states.append(child)
            arcs.append((n,t,r,len(seq),seq))
        if len(arcs)==ptr[-1]:arcs.append((n,n,0,2000,()))
    if not arcs:return None
    src,dst,rew,cost=np.asarray([a[:4]for a in arcs],dtype='i').T
    idx=np.arange(len(arcs),dtype='i')
    ptr=np.asarray(ptr,dtype='i')
    served=rew>0;target=dst[served];two=rew[served]>1
    length=len(states)
    times=[np.zeros(length,dtype='i')]
    policy=[None]
    for level in range(1,31):
        eta=np.full(length,9000,dtype='i')
        exact=times[-1][target]
        if level>1:exact[two]=times[-2][target[two]]
        for _ in range(25):
            candidate=eta[dst]
            candidate[served]=exact
            candidate+=cost
            better=np.minimum.reduceat(candidate,ptr)
            if not (better<eta).any():break
            eta=np.minimum(eta,better)
        if eta.min()>405:break
        times.append(eta)
        policy.append(np.minimum.reduceat(np.where(candidate==eta[src],idx,len(arcs)),ptr))
    return lookup,arcs,np.stack(times,axis=1),policy

def read_plan(arcs,policy,root,n,steps):
    out=[]
    while n>0 and len(out)<steps:
        e=policy[n][root]
        if e>=len(arcs):return
        _,root,r,_,seq=arcs[e]
        if not seq:return
        out.extend(seq)
        n-=r
    return tuple(out)

@lru_cache(4096)
def project(k,i,z,sty,h,cap,store,depth,width):
    table=closure(k,i,sty,cap,store)
    if table is None:return ()
    lookup,arcs,times,policy=table
    rate=max(18,layout(k).mean)
    best=-1e9;solution=None;seen={}
    frontier=[(z,0,(),0.)]
    for d in range(depth+1):
        pool={}
        for state,n,prefix,bonus in frontier:
            t=len(prefix)
            if t>h:continue
            idx=lookup.get(state)
            if idx is not None:
                tt=times[idx]
                rem=h-t
                have=int(tt.searchsorted(rem,side='right'))-1
                if have>0:
                    done=int(tt[have])
                    gap=min(rate*1.4,int(tt[have+1]-done))if have+1<len(tt)else rate
                    value=n+have+min(.96,(rem-done)/max(8,0.25*rate+0.75*gap))
                    value+=.0009*bonus-.00015*(t+done)
                    if value>best:
                        best=value;solution=prefix,idx,have
            if d>=depth or t>=110:continue
            current=merit(state)
            for end,r,moves,delay in shifts(k,i,state,sty,1):
                newt=t+len(moves)
                if seen.get((end,n+r),999)<=newt:continue
                seen[(end,n+r)]=newt
                val=merit(end)
                change=bonus+(80-newt)*(r+val-current)
                score=n+r+val+.001*change-newt/rate
                if end not in pool or score>pool[end][0]:
                    pool[end]=score,(end,n+r,prefix+moves,change)
        if not pool:break
        frontier=[pair for score,pair in sorted(pool.values(),key=lambda x:-x[0])[:width]]
    if solution:
        prefix,idx,n=solution
        if len(prefix)>=42:return prefix[:42]
        tail=read_plan(arcs,policy,idx,n,42-len(prefix))
        if tail:return (prefix+tail)[:42]
    return ()

from cross import transfer
@lru_cache(64)
def eligible(k):
    if area(k)<0 or len(k.onions)!=1 or len(k.plates)!=1 or len(k.goals)!=1:return False
    # The recurring-service table deliberately excludes one-off shelf states.
    # Retain the earlier handoff planner when a wall shortcut is available.
    if transfer(k):return False
    if k.ring and max(layout(k).work.values())<=8:return False
    return True

class History:
    def __init__(self):
        self.old=None;self.a=4;self.n=0
        self.err=[0,0,0]
        self.active=False;self.route=[];self.style=0
        self.revisit={}
        self.events=0
        self.short=0.
        self.until=0
    def see(self,k,z,i):
        old=self.old
        self.old=z
        if old is None:return
        self.n+=1
        j=1-i
        same=False
        for m in range(3):
            b=predict(k,old,j,m)
            v,_=step(k,old,*((b,self.a)if i else(self.a,b)))
            self.err[m]+=int(v!=z)
            same|=(v==z)
        self.short=.90*self.short+int(not same)
        if min(self.err)<self.err[self.style]:
            self.style=self.err.index(min(self.err))
            self.route.clear()
        if old[2+j]!=z[2+j]:self.events+=1
        minimum=(17,24,29,20,23)[MODE]
        if self.n>=minimum:
            if not self.active and self.events>=2 and min(self.err)<=.07*self.n and self.short<1.25:self.active=True
            if self.active and (min(self.err)>.145*self.n or self.short>2.5):self.active=False
        if old[4]!=z[4]:self.revisit.clear()
        self.revisit[z]=1+self.revisit.get(z,0)
    def plan(self,k,z,i,h):
        if not self.active or self.revisit[z]>=3 or self.n<self.until:
            self.route.clear()
            return
        if self.route and self.route[-1][0]!=z:self.route.clear()
        if not self.route:
            seq=()
            if h>62:
                cap,storage,depth,width=((1650,0,7,8),(1750,0,8,8),(1900,0,9,9),(2000,int(k.ring),8,8),(2200,0,11,10))[MODE]
                seq=project(k,i,z,self.style,h,cap,storage,depth,width)
            if not seq:seq=solve(k,i,z,self.style,min(97,h),0)
            if not seq:
                self.until=self.n+4
                return
            v=z
            for a in seq[:32]:
                self.route.append((v,a))
                b=predict(k,v,1-i,self.style)
                v,_=step(k,v,*((b,a)if i else(a,b)))
            self.route.reverse()
        return self.route.pop()[1]

def attempt(k,z,i,r,h):
    if not eligible(k):return
    r.see(k,z,i)
    return r.plan(k,z,i,h)

def choose(e,obs,old):
    if not eligible(e.k):return old(e,obs)
    if not hasattr(e,'tempo24'):e.tempo24=History()
    r=e.tempo24
    z=encode(e.k,obs)
    a=attempt(e.k,z,e.role,r,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
