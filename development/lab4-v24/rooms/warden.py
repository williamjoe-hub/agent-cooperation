"""Experimental route timing and traffic handling for weak model-free teammates."""
from functools import lru_cache
from brigade24 import face, Run, SERVICE, WALL, BITS, events, finish
from lane24 import walk_to
from robust import journeys
from collections import deque

@lru_cache(128)
def distance(k,end):
    # Reverse shortest path to a floor position, including the final facing.
    p=end//4
    d={p:0}
    q=[p]
    for a in q:
        for r in k.moves[4*a][:4]:
            b=r//4
            if b in d:continue
            d[b]=d[a]+1;q.append(b)
    return d

def first(k,s,end):
    if s==end:return 5
    if s//4==end//4:return end%4
    return walk_to(k,s,end//4,-1)

def extras(k,s,h,p,q,w,it):
    if h!=1:return
    paths=journeys(k,s,-1)
    for c,v in it:
        if v==3:
            if c in WALL or max(p,q)<=20:continue
        elif v==5:
            if min(p,q)>20:continue
        elif v!=9:continue
        for dest,path in paths.get(c,()):
            n=len(path);u=p if p>20 else max(0,p-n);b=q if q>20 else max(0,q-n)
            yield n,(dest,v,u,b,w),c,path

def unload(k,z,i):
    s=z[i];q=z[1-i]//4;h=z[2+i]
    paths=journeys(k,s,-1)
    used=dict(z[5])
    choices=[]
    for c in k.counters:
        if c in used or c in WALL:continue
        for pose,path in paths.get(c,()):
            score=len(path)+3*(pose//4==q)
            choices.append((score,c,path[0]))
    return min(choices)[2] if choices else None

class Guard:
    def __init__(self):
        self.stay=self.idle=self.got=self.jam=self.touch=self.cons=self.trips=0
        self.rest={};self.hist={};self.visits={};self.fails={}
        self.plans=None;self.old=None;self.last=None;self.trial=None
        self.t=0;self.earlier=None;self.copies={}
        self.sales=self.loads=self.plates=0
    def watch(self,k,z,i,act):
        old=self.old;self.old=z
        if old is None:return
        self.t+=1
        j=i^1;s,b,h,g=z[i],z[j],z[i+2],z[j+2];p=s//4;q=b//4
        prev=old[i];mate=old[j];r=mate//4
        self.stay=self.stay+1 if q==r else 0
        self.idle=self.idle+1 if old[2:]==z[2:] else 0
        self.touch=self.touch+1 if old[i+2]==h else 0
        self.cons=self.cons+1 if old[j+2]==g else 0
        blocked=k.moves[prev][act]//4!=p
        self.jam=self.jam+1 if blocked else 0
        if old[2:]!=z[2:]:self.copies.clear()
        self.copies[z]=self.copies.get(z,0)+1
        if blocked:
            cell=k.moves[prev][act]//4
            self.fails[cell]=self.fails.get(cell,0)+1
        if self.trial:
            tile,side=self.trial
            v=self.rest.setdefault((tile,side),[0,0])
            v[0]+=int(tile==p);v[1]+=1;self.trial=None
        if g!=old[j+2]:
            if g==9:self.plates+=1
            if old[j+2]==3 and face(mate)in k.pots:self.loads+=1
            if old[j+2]==9 and face(mate)in k.goals:self.sales+=1
        target=k.moves[mate][b%4]//4
        if r==q and mate==b and not blocked:target=r
        if r==q and g!=old[j+2]:target=r
        for token in ((r,None),(r,old[j+2])):
            d=self.hist.setdefault(token,{})
            d[target]=d.get(target,0)+1
        self.visits[q]=self.visits.get(q,0)+1
    def service(self,k,z,i,c):
        tile,v,w=SERVICE[c]
        s,b=z[i],z[1-i];p=s//4;q=b//4
        if tile!=q or p==tile:return
        g=z[3-i]
        hist=self.hist.get((q,g),{})
        if sum(hist.values())<5:hist=self.hist.get((q,None),{})
        if c==9:v,w=w,v
        pref=hist.get(w,0)-hist.get(v,0)
        d=distance(k,s)
        def score(side):
            hit,total=self.rest.get((tile,side),(0,0))
            return min(3,hist.get(v+w-side,0))*.85+5*(hit+1)/(total+6)-.18*d[side]
        a,b=score(v),score(w)
        side=v if a>=b else w
        if self.jam>=6 and p in (v,w):side=v+w-p
        if p==side:
            self.trial=tile,p
            return (-9,9,1,-1).index(tile-p)
        return walk_to(k,s,side,q)
    def move(self,k,z,i,end,c,mode):
        s,b,h,g=z[i],z[i^1],z[i+2],z[3-i]
        p=s//4;q=b//4;dest=end//4
        if p==dest:
            if s!=end:return end%4
            if h==5 and c in k.pots and z[4][int(c==32)]:return 4
            return 5
        if c in SERVICE:
            alt=self.service(k,z,i,c)
            if alt is not None:return alt
        d=distance(k,end)
        hist=self.hist.get((q,g),{})
        if sum(hist.values())<4:hist=self.hist.get((q,None),{})
        total=sum(hist.values())
        def prob(cell):
            return (hist.get(cell,0)+(.8 if cell==q else .35))/(total+2.)
        predicted=face(b)
        chosen=None
        for a,n in enumerate(k.moves[s][:4]):
            x=n//4
            if x==p:continue
            value=d[x]
            if x==q:
                value+=(1.3+2.0*(prob(q)+prob(p))+.45*min(5,self.jam)+.25*min(6,self.stay))
            else:
                value+=min(.8,.05*self.fails.get(x,0))+.04*min(8,self.visits.get(x,0))
                value+=2.1*prob(x)
                if x==predicted:value+=.08
            row=(value,a)
            if chosen is None or row<chosen:chosen=row
        if self.jam==1 and abs(q-p)in (2,8,10,18):return 4
        if chosen is None:return
        if self.jam and abs(q-p)in (1,9)and face(b)==p and q not in (10,16,52):
            options=[(d[x//4],j)for j,x in enumerate(k.moves[s][:4])if x//4 not in(p,q)]
            if options:return min(options)[1]
        return chosen[1]
    def plan(self,k,z,i,t,mode):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        q=b//4;p=s//4
        if h==5 and min(ps)>20 or h==3 and max(ps)<=20:
            self.plans=None;return unload(k,z,i)
        w=sum(BITS.get(c,0)for c,v in it if v==3)
        signature=(h,tuple(x if x>20 else 0 for x in ps),it)
        if self.plans and self.plans[0]!=signature:self.plans=None
        if self.jam>=3 or self.touch%16==13 or self.copies.get(z,0)>=3:self.plans=None
        if self.plans is None:
            options=[]
            taken=dict(it)
            for job in events(k,s,h,*ps,w):
                dt,rest,c,path=job
                if h==3 and c in taken:continue
                options.append(job)
            options.extend(extras(k,s,h,*ps,w,it))
            if not options:return
            n=min(6,max(1,t//58+1))
            if mode in (2,4):n=min(n,3)
            if mode in (3,5):n=min(n,2)
            if mode==6:n=1
            if q in (52,43,51)and g==5:n=min(n,3)
            def estimate(job):
                dt,y,c,path=job
                value=dt+finish(k,*y,n-int(c==17))
                if c not in SERVICE and y[0]//4==q:
                    value+=min(32,3+self.stay+3*self.jam)
                if c in WALL and h==3:
                    if q in (31,40,49):
                        value+=min(12,.65*self.stay)
                    if q%9<3 and g==1 and self.cons<10:value+=2
                if self.jam and k.moves[s][path[0]]//4==q:value+=2
                return value,dt,c
            while True:
                pick=min(options,key=estimate)
                if n==1 or estimate(pick)[0]<=t:break
                n-=1
            dt,y,c,path=pick
            end=y[0]
            self.plans=(signature,end,c)
        _,end,c=self.plans
        return self.move(k,z,i,end,c,mode)

def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):e.ward24=Guard()
    g=e.ward24;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    t=r.t;err=min(s.loss)
    weak=t>=12 and err>=max(3,.19*t) and (s.prob[6]>.62 or err>.46*t)
    if mode<7:
        weak=weak and (not w.held or t>=90 and 95*w.held<t)and (w.fed<max(2,t/42))
    if mode==0:
        u=old(e,o,gate or weak)
    else:
        u=old(e,o,gate)
        if weak and (not gate or mode>=7):
            a=g.plan(e.k,s.previous,e.role,o['remaining'],mode)
            if a is not None:u=a
        else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'broader'
    return u
