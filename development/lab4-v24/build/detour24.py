"""Cook a timed pipeline when the other chef stops doing useful work.

Two-step macros choose both the source and the interaction facing at the
destination. Value iteration at these stopping times explicitly models the
other pot's countdown and the opportunity to start another soup while it
cooks. Only geometry and pure state functions are cached across episodes.
"""
from functools import lru_cache
from robust import journeys
from dynamics import step

@lru_cache(12288)
def paths(k,s,wall,cells):
    d=journeys(k,s,wall)
    return tuple((c,u,a) for c in cells for u,a in d.get(c,()))

def keep(out,k,a):
    if k not in out or len(a)<len(out[k]):out[k]=a

@lru_cache(32768)
def routes(k,s,wall,hand,source,dest):
    """Minimize time to each useful working side, accounting for rotations."""
    a={}
    starts=paths(k,s,wall,source) if not hand else ((-1,s,()),)
    for c,u,p in starts:
        for d,q,b in paths(k,u,wall,dest):
            keep(a,(c,d,q),p+b)
    return tuple((c,d,q,x)for(c,d,q),x in a.items())

def cool(ts,d):
    return tuple(max(0,x-d)if x<=20 else x for x in ts)

def place(ts,j,p):
    return ts[:j]+(p,)+ts[j+1:]

@lru_cache(16384)
def services(k,s,wall,already,src,p):
    ans={}
    for c,d,q,a in routes(k,s,wall,already,src,(p,)):
        for g,u,b in paths(k,q,wall,k.goals):
            v=(c,u)
            lst=ans.setdefault(v,[])
            if not any(len(aa)<=len(a)and len(bb)<=len(b)for aa,bb in lst):lst.append((a,b))
    return tuple((c,u,a,b)for(c,u),L in ans.items()for a,b in L)

@lru_cache(4096)
def sources(k,it,h):
    return (k.onions if h==3 else k.plates if h==5 else ())+tuple(c for c,t in it if t==h)

def remove(it,c):
    return tuple(e for e in it if e[0]!=c)

@lru_cache(65536)
def jobs(k,s,h,ts,it,wall):
    a=[]
    if h==9 or h==1:
        if h==9 or any(x==9 for c,x in it):
            for c,d,q,x in routes(k,s,wall,h==9,sources(k,it,9),k.goals):
                a.append((q,1,cool(ts,len(x)),remove(it,c),1,x))
    if h==9:return tuple(a)
    if h in (1,3)and max(ts)>20:
        for j,p in enumerate(k.pots):
            if ts[j]<=20:continue
            # A countertop ingredient is used only if it brings this pot closer.
            choices={}
            for c,d,q,x in routes(k,s,wall,h==3,sources(k,it,3),(p,)):
                v=choices.get(q)
                if v is None or len(v[1])>len(x):choices[q]=(c,x)
            for q,(c,x)in choices.items():
                r=place(cool(ts,len(x)),j,19 if ts[j]==21 else ts[j]-1)
                a.append((q,1,r,remove(it,c),0,x))
    if h in (1,5)and min(ts)<=20:
        for j,p in enumerate(k.pots):
            if ts[j]>20:continue
            choices={}
            for c,u,x,b in services(k,s,wall,h==5,sources(k,it,5),p):
                wait=max(0,ts[j]+1-len(x))
                val=len(x)+wait+len(b)
                if u not in choices or val<choices[u][0]:
                    choices[u]=(val,c,x[:-1]+(4,)*wait+(5,)+b)
            for u,(n,c,x)in choices.items():
                a.append((u,1,place(cool(ts,n),j,23),remove(it,c),1,x))
    if h in (3,5)and not a:
        # A held plate cannot cook; discard it at a reachable, unoccupied shelf.
        stock=dict(it)
        drops=[]
        for c,dests in journeys(k,s,wall).items():
            if c in k.counters and c not in stock:
                for q,x in dests:
                    need=k.onions if h==5 else k.plates
                    nxt=min((k.dist[b].get(q,40)for b in need),default=40)
                    drops.append((len(x)+nxt,len(x),q,c,x))
        for _,n,q,c,x in sorted(drops)[:2]:
            stock=tuple(sorted(it+((c,h),))) if len(it)<3 else it
            a.append((q,1,cool(ts,n),stock,0,x))
    return tuple(a)

@lru_cache(98304)
def best(k,s,h,ts,it,wall,orders):
    # Discount completion times, so a first delivery already within reach
    # is not sacrificed for a questionable shortcut to the next.
    res=(-1.,0,())
    for q,v,pt,ground,r,moves in jobs(k,s,h,ts,it,wall):
        n=len(moves)
        score=r
        if orders>r:
            nxt=best(k,q,v,pt,ground,wall,orders-r)
            if nxt[0]<0 and not r:continue
            score+=max(0,nxt[0])
        score*=.982**n
        if (score,-n)>res[:2]:res=(score,-n,moves)
    return res

def first(k,z,i,wall,orders):
    return best(k,z[i],z[2+i],z[4],z[5],wall,orders)

def around(k,z,i,d,mode,remain):
    j=1-i
    s,q,h,y,ts,it=z[i],z[j],z[2+i],z[2+j],z[4],z[5]
    cell=q//4
    # Replay only while all job preconditions continue to hold.
    if d.plan:
        expected,a=d.plan[-1]
        if expected==(s,h,ts,it)and (k.moves[s][a]//4!=cell or d.bump==0):
            d.plan.pop()
            return a
        d.plan.clear()
    n=1 if remain<45 or mode==1 else 2
    openval,_,x=first(k,z,i,-1,n)
    if not x:return
    pose=s;when=888
    for t,a in enumerate(x):
        pose=k.moves[pose][a]
        if pose//4==cell:
            when=t;break
    if when<min(len(x),7) or d.bump:
        sheltered,_,alt=first(k,z,i,cell,n)
        # If the occupied square lies on a one-way route back, planning two
        # deliveries may be impossible even when the first one is feasible.
        if not alt and n>1:sheltered,_,alt=first(k,z,i,cell,1)
        if alt and (sheltered>openval*.895 or d.stop>=5 or d.bump>=2 or d.visits>=4):
            x=alt
        elif when==0 and (d.bump>=2 or d.visits>=3 or d.stop>6):
            return d.release(k,z,i)
    w=z
    for a in x[:23]:
        d.plan.append(((w[i],w[i+2],w[4],w[5]),a))
        if k.moves[w[i]][a]//4==cell:break
        w,_=step(k,w,*((4,a)if i else(a,4)))
    d.plan.reverse()
    return d.plan.pop()[1] if d.plan else None


class Watch:
    def __init__(self):
        self.plan=[]
        self.old=None
        self.tick=0
        self.bump=self.stop=self.drag=self.barren=self.idle=self.twin=0
        self.own=self.theirs=self.served=self.acts=0
        self.changes=self.turns=0.
        self.last=4
        self.counter={}
        self.cells={}
        self.visits=self.opens=0
        self.until=self.released=0
        self.prevent=0
    def update(self,k,z,i):
        j=1-i;o=self.old;self.old=z
        self.tick+=1
        if o is None:return
        h,v=z[i+2],z[j+2]
        change=o[j+2]!=v
        full=o[4]!=z[4]
        served=any(o[l+2]==9 and z[l+2]==1 and o[5]==z[5] for l in (0,1))
        useful=any(p>20 and p!=q or p<=20 and q>20 for p,q in zip(o[4],z[4]))or served
        benefit=(change and useful and (o[j+2] in (3,5,9)))
        self.own+=int(useful and o[i+2]!=h)
        self.theirs+=int(benefit)
        self.served+=int(served)
        self.acts+=int(change)
        self.changes=.972*self.changes+change
        self.turns=.972*self.turns+1
        self.bump=self.bump+1 if k.moves[o[i]][self.last]//4!=z[i]//4 else 0
        self.stop=self.stop+1 if z[j]//4==o[j]//4 else 0
        self.drag=self.drag+1 if not change else 0
        self.barren=self.barren+1 if not useful else 0
        self.idle=self.idle+1 if not full and not served else 0
        self.twin=self.twin+1 if h==v and h!=1 else 0
        if useful:
            self.counter.clear()
            self.opens=0
            if benefit:self.until=min(self.until,self.tick+3)
        pair=(z[i]//4,z[j]//4,h,v)
        self.visits=self.counter[pair]=self.counter.get(pair,0)+1
        self.cells[z[i]//4]=self.tick
    def trigger(self,k,z,i,r,mode,kind):
        if self.tick<10 or self.tick<=self.prevent:return False
        if self.tick<=self.until:return True
        if mode==0:return False
        learned=r.prob[6]>.38 or min(r.loss)>.28*r.n or kind==6
        low=self.turns>=13 and self.changes<.070*self.turns
        s=(self.idle>=17 and self.barren>=19 or self.visits>=6 and self.idle>=10 or self.stop>=16 and self.idle>=6)
        forced=self.idle>=29 or self.idle>=13 and self.visits>=8
        if mode<=2:
            yes=forced or (learned and (s or low and self.drag>=21))
        elif mode==3:
            yes=forced or (learned and (s or low or self.drag>=14 or self.visits>=6))
        elif mode==4:
            yes=forced or (learned and (self.idle>=13 or self.drag>=12 or self.stop>=8 or self.visits>=4))
        elif mode==5:
            yes=(learned or forced)
        else:yes=True
        if yes:
            self.until=self.tick+(28 if mode<=2 else 66 if mode<=4 else 140)
            self.plan.clear()
        return yes
    def release(self,k,z,i):
        # Draw a persistently blocking teammate away from a shared resource.
        s=z[i];q=z[1-i]//4
        self.opens+=1
        d=min(7,2+self.opens//2)
        if self.opens%5==0:
            self.prevent=self.tick+9
            return None
        rows=[]
        for a,u in enumerate(k.moves[s][:4]):
            if u//4 in (q,s//4):continue
            freq=self.cells.get(u//4,-300)
            score=freq+1.7*sum(m//4==u//4 for m in k.moves[u][:4])
            rows.append((score,a))
        self.released=self.tick+d
        if rows:return min(rows)[1]
        return 4
    def act(self,k,z,i,mode,remaining):
        if self.tick<self.released and self.visits>=2 and self.stop>=5:return 4
        return around(k,z,i,self,mode,remaining)

