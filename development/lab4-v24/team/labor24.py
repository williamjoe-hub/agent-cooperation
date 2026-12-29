"""Plan stove loads and bowl runs as two asynchronously scheduled chains."""
from functools import lru_cache
from operator import itemgetter
from robust import journeys
from transfer8 import walls
from dynamics import step
class Labor:
    def __init__(self,k,regions=None,slots=3,variant=0):
        self.k=k
        self.regions=regions
        self.shelves=walls(k)
        self.slots=slots
        self.variant=variant
        self.steps={}
        self.book={}
        self.pots=k.pots;self.O=k.onions[0];self.B=k.plates[0];self.G=k.goals[0]
        self.sides=[set(k.floor),set(k.floor)]if regions is None else regions
        self.group={s:tuple(i for i in range(2)if s//4 in self.sides[i])for s in k.moves}
        # relay candidate slots, ranked separately for each delivery type
        self.eligible={}
        for i in (0,1):
            for p in self.pots:
                for j,(src,dest)in enumerate(((self.O,p),(self.B,p),(p,self.G))):
                    def trips(c):
                        return min((self.k.link[src,c]+self.k.link[c,dest],
                                    max(self.k.link[src,c],self.k.link[c,dest])))
                    z=[]
                    for c in self.shelves:
                        if not self.has(i,c)or not self.has(1-i,c):continue
                        x,y=k.link[src,c],k.link[c,dest]
                        if regions is None and x+y>k.link[src,dest]+5:continue
                        z.append((x+y+.3*abs(x-y),c))
                    self.eligible[i,p,j]=tuple(c for _,c in sorted(z)[:slots])
    def has(self,i,c):
        return any(i in self.group[s] and d==1 for s,d in self.k.dist[c].items())
    def reach(self,i,s):
        if (i,s)in self.steps:return self.steps[i,s]
        if self.regions is None:
            a=journeys(self.k,s,-1)
        else:
            key=self.sides[i]
            a={}
            seen={s}
            q=[(s,())]
            for u,leg in q:
                c=u//4+(-self.k.w,self.k.w,1,-1)[u%4]
                if c in self.k.first:
                    a.setdefault(c,[]).append((u,leg+(5,)))
                for f,v in enumerate(self.k.moves[u][:4]):
                    if v//4 in key and v not in seen:
                        seen.add(v)
                        q.append((v,leg+(f,)))
        self.steps[i,s]=a
        return a
    def walk(self,i,s,orders):
        key=i,s,orders
        if key in self.book:return self.book[key]
        out={s:((),())}
        for z in orders:
            nxt={}
            for loc,(moves,ticks)in out.items():
                for f,p in self.reach(i,loc).get(z,()):
                    a=moves+p
                    if f not in nxt or len(a)<len(nxt[f][0]):
                        nxt[f]=(a,ticks+(len(a),))
            out=nxt
        routes=[(len(m),u,m,t)for u,(m,t)in out.items()]
        result=self.book[key]=sorted(routes)[:2]
        return result
    def choices(self,i,s,t,p,bowl):
        tag=i,s,t,p,bowl
        if tag in self.book:return self.book[tag]
        k=self.k
        o=self.B if bowl else self.O
        end=(self.G,)if bowl else ()
        direct=self.walk(i,s,(o,p)+end)
        options=[]
        for d,x,m,q in direct:
            options.append((0,0,x,t,m,(),q[1],0,d,0,0))
        others=[]
        for c in self.eligible[i,p,bowl]:
            for d,x,m,q in self.walk(i,s,(o,c)):
                for e,y,n,r in self.walk(1-i,t,(c,p)+end):
                    if x//4==self.pos(t,n[:r[0]])//4:continue
                    cost=d+e+.1*abs(d-e)
                    others.append((cost,(1,c,x,y,m,n,r[1],r[0],d,e,d)))
        if bowl:
            for c in self.eligible[i,p,2]:
                for d,x,m,q in self.walk(i,s,(o,p,c)):
                    for e,y,n,r in self.walk(1-i,t,(c,self.G)):
                        if x//4==self.pos(t,n[:r[0]])//4:continue
                        cost=d+e+.1*abs(d-e)
                        others.append((cost,(2,c,x,y,m,n,q[1],r[0],d,e,d)))
        options.extend(row for _,row in sorted(others)[:self.slots])
        self.book[tag]=options
        return options
    def pos(self,s,path):
        for a in path:s=self.k.moves[s][a]
        return s
    def run(self,z,nstep=400,width=40,bias=.2):
        beam=[(0,0,z[0],z[1],0,0,0,0,(),0,None)]
        best=(0,0,None)
        for depth in range(126):
            options={}
            for a,b,s,t,v,w,at,bt,slots,n,prefix in beam:
                occupied=dict(slots)
                for i,(left,right,x,y) in enumerate(((a,b,s,t),(b,a,t,s))):
                    for j,(p,stage,deadline)in enumerate(((self.pots[0],v,at),(self.pots[1],w,bt))):
                        bowl=stage==3
                        for kind,c,u,q,ma,mb,op,grab,A,B,put in self.choices(i,x,y,p,bowl):
                            # Deadlines are times in the order of the environment's
                            # two interactions. A drop and a pickup may share a tick.
                            launch=occupied.get(c,0) if c else 0
                            first=left;second=right
                            if kind!=1:
                                first=max(first,deadline-op)
                            if kind:
                                first=max(first,launch-put)
                                second=max(second,first+put+i-grab)
                                if kind==1:
                                    second=max(second,deadline-op)
                            act1=first+A;act2=second+B
                            done=act2 if kind else act1
                            if done>nstep:continue
                            press=(second if kind==1 else first)+op
                            stop=press+20 if stage==2 else press
                            stage2=(stage+1)&3
                            v1,w1,aa,bb=(v,stage2,at,stop) if j else (stage2,w,stop,bt)
                            total=n+bowl
                            cut=min(act1,act2)
                            stash=tuple((cell,tm)for cell,tm in slots if cell!=c and tm>cut)
                            if c and second+grab+1-i>cut:stash+=((c,second+grab+1-i),)
                            r,l,h,g=(act2,act1,q,u)if i else(act1,act2,u,q)
                            score=max(l,r)+bias*min(l,r)-3.5*total
                            if v1==3:score+=.12*max(0,aa-cut)
                            if w1==3:score+=.12*max(0,bb-cut)
                            # Penalize overdue jobs, but allow postponement if the
                            # other chef has room to work in the unfinished window.
                            if abs(l-r)>18:score+=(abs(l-r)-18)*.22
                            key=(h,g,v1,w1,(r-l)//5)
                            prev=options.get(key)
                            if prev and prev[0]<=score:continue
                            link=(prefix,(i,first,second,ma,mb))
                            node=(r,l,h,g,v1,w1,aa,bb,stash,total,link)
                            options[key]=score,node
                            if bowl and (total,-max(done,l,r))>best[:2]:best=(total,-max(done,l,r),link)
            if not options:break
            beam=[row for v,row in sorted(options.values(),key=itemgetter(0))[:width]]
        stages=[]
        node=best[-1]
        while node:
            node,task=node;stages.append(task)
        paths=[[],[]]
        for i,a,b,ma,mb in reversed(stages):
            if ma:paths[i].extend([4]*(a-len(paths[i])));paths[i].extend(ma)
            if mb:paths[1-i].extend([4]*(b-len(paths[1-i])));paths[1-i].extend(mb)
        for p in paths:p.extend([4]*(-best[1]-len(p)))
        return best[:2],tuple(zip(*paths))
def split(k):
    w=k.w
    for c in range(2,k.w-2):
        if sum(p%w==c for p in k.floor)>1:continue
        left={p for p in k.floor if p%w<c}
        right={p for p in k.floor if p%w>c}
        if not left or not right:continue
        yield left,right
