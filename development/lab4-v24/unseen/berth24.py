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
    elif extra in (5,6):
        if h==5 or h==9:sites=tuple(legacy)
        if h==3 and it:
            sites=tuple(c for c in sites if c in k.pots or c in legacy)
        if h==3 and len(it)>=2 and any(c in k.pots for c in sites):
            sites=tuple(c for c in sites if c in k.pots)
        if h==1 and len(it)>=2:sites=tuple(legacy)
        if not sites:sites=tuple(legacy)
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

def audit(k,i,z,sty,extra=1):
    for end,n,moves,delay in expand(k,i,z,sty,extra):
        state=z;cnt=0
        for a in moves:
            b=predict(k,state,1-i,sty)
            state,r=step(k,state,*((b,a)if i else(a,b)))
            cnt+=r
        assert state==end and cnt==n,(z,i,sty,moves,end,n,state,cnt)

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
    (117,12,5,.0035),
    (91,13,6,.003),
]
@lru_cache(1024)
def solve(k,i,z,sty,left,mode):
    cap,width,extra,pref=PROFILES[mode]
    horizon=min(cap,left)
    cost=1./layout(k).mean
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
            for end,n,seq,delay in expand(k,i,state,sty,extra):
                t=len(old)+len(seq)
                total=n+count
                if seen.get((end,total),999)<=t:continue
                if t>horizon+20:continue
                if t>horizon and mode in (6,7):
                    v=state;total=count
                    for a in seq[:horizon-len(old)]:
                        b=predict(k,v,1-i,sty)
                        v,r=step(k,v,*((b,a)if i else(a,b)))
                        total+=r
                    end=v;t=horizon;n=total-count
                if t<=left and n and (total,-t)>success:
                    success=(total,-t)
                    if horizon==left:chosen=old+seq
                value=merit(end)
                adv=bonus+pref*(horizon-t)*(n+value-val)-.008*delay
                score=total+value*(.81 if t>=horizon else 1.)+adv-t*cost
                if t>=horizon:
                    if horizon==left and success[0]:continue
                    if score>best:best=score;chosen=old+seq
                    continue
                idx=max(d+1,t//6)
                if idx>=len(grid):continue
                dest=grid[idx]
                if end not in dest or dest[end][0]<score:
                    dest[end]=score,total,old+seq,adv
        grid[d]=None
    return chosen

class Forecast:
    def __init__(self):
        self.old=None
        self.action=4
        self.err=[0,0,0]
        self.n=0
        self.active=False
        self.route=[]
        self.style=0
        self.last_plan=-100
        self.revisit={}
        self.did_work=0
    def watch(self,k,z,i):
        old=self.old
        self.old=z
        if old is None:return
        self.n+=1
        for m in range(3):
            b=predict(k,old,1-i,m)
            v,_=step(k,old,*((b,self.action) if i else (self.action,b)))
            self.err[m]+=int(v!=z)
        if min(self.err)<self.err[self.style]:self.style=self.err.index(min(self.err))
        if self.n>=10:
            if not self.active and min(self.err)<=.090*self.n:self.active=True
            elif self.active and min(self.err)>.155*self.n:self.active=False
        if old[4]!=z[4]:self.revisit.clear()
        self.revisit[z]=1+self.revisit.get(z,0)
    def plan(self,k,z,i,left):
        if not self.active or self.revisit[z]>=3:
            self.route.clear()
            return
        if self.route and self.route[-1][0]!=z:self.route.clear()
        if not self.route:
            cap=PROFILES[MODE][0]
            actions=solve(k,i,z,self.style,min(cap+1,left),MODE)
            if not actions:return
            self.last_plan=self.n
            v=z
            for a in actions[:23]:
                self.route.append((v,a))
                b=predict(k,v,1-i,self.style)
                v,_=step(k,v,*((b,a)if i else(a,b)))
            self.route.reverse()
        return self.route.pop()[1]

def choose(e,obs,old):
    if area(e.k)<0 or e.k.ring and max(layout(e.k).work.values())<=8:return old(e,obs)
    if not hasattr(e,'wave24'):e.wave24=Forecast()
    r=e.wave24
    z=encode(e.k,obs)
    r.watch(e.k,z,e.role)
    a=r.plan(e.k,z,e.role,obs['remaining'])
    if a is None:r.action=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.action=enact(e,a)
    return r.action
