"""Reserve workstation time based on evidence of the next teammate interaction.
Re-evaluate jobs at interaction boundaries or after an unplanned contact.
"""
from functools import lru_cache
from road24 import INF,feed,after,stove,via,delivery,servelegs,future,Traffic
from dynamics import step,encode
from robust import journeys
from work13 import enact,area

def ticks(ts,n):
    return (after(ts[0],n),after(ts[1],n)) if len(ts)>1 else (after(ts[0],n),)

class Watch(Traffic):
    def watch(self,k,z,i):
        o=self.prev;self.observe(k,z,i)
        q=z[1-i];p=z[3-i]
        if not o:
            self.times={3:[],5:[],9:[]};self.busy={}
            self.raw={};self.due=[];self.eta=-1
            self.record=[];self.own=0;self.targeted=-1;self.ending=-1
            self.food=[0]*len(k.pots);self.plate=[0]*len(k.pots)
            self.tries=[0]*2;self.movements=[];self.strike=0;self.drive=0
            self.park=0;self.where=set();self.bump=0
            self.coupon=0;self.stand=0;self.sequence=()
            return
        q0=o[1-i];g0=o[3-i]
        self.movements.append(int(q//4!=q0//4))
        self.record.append((q,p))
        self.record=self.record[-24:]
        self.where={v//4 for v,h in self.record}
        self.stand=self.stand+1 if q//4==q0//4 else 0
        if g0!=p:
            cell=q0//4+(-k.w,k.w,1,-1)[q0%4]
            if cell in k.pots:
                j=k.pots.index(cell)
                if g0==3:self.food[j]+=1
                if g0==5:self.plate[j]+=1
                if g0 in self.busy:self.times[g0].append(self.t-self.busy[g0][0])
            if g0==9 and cell in k.goals and 9 in self.busy:
                self.times[9].append(self.t-self.busy[9][0])
            if p!=1:
                self.busy[p]=(self.t,q)
                if p==3:self.tries[0]+=1
                if p==5:self.tries[1]+=1
        if z[2+i]!=o[2+i]:
            c=o[i]//4+(-k.w,k.w,1,-1)[o[i]%4]
            if c in k.pots or c in k.goals:self.own+=1
        if self.clash:self.bump+=1
        else:self.bump=max(0,self.bump-1)
        if self.clash and k.moves[o[i]][self.move]//4!=q0//4:self.strike=3
        else:self.strike=max(0,self.strike-1)
        self.coupon=max(0,self.coupon-1)
        self.drive=max(0,self.drive-1)

def forecast(k,z,i,w,variant):
    # A proposed job is a predicted successful delivery of one onion or removal of soup.
    s,q,h,g,ts,stock=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if g==9 or w.still>=8 or w.held>=29 and len(w.where)<=4:return
    proposals=[]
    for j,t in enumerate(ts):
        task=3 if t>20 else 5
        if g not in (1,task):continue
        p=k.pots[j]
        if g==task:
            dt=k.dist[p].get(q,99)
            first=p
        else:
            sources=k.onions if task==3 else k.plates
            dt,first=min((k.dist[c].get(q,99)+k.link[c,p],c)for c in sources+tuple(c for c,v in stock if v==task))
        if dt>22:continue
        if task==5 and g==1 and (t>dt+5 or h==5):continue
        col=int(task==5)
        cnt=w.hits[col];strike=w.tries[col]
        amount=(w.plate if col else w.food)[j]
        if w.t>55 and not cnt and g==1:continue
        backlog=0.
        if g!=1:
            eta=w.busy.get(g)
            if eta:
                start=k.dist[p].get(eta[1],99)
                backlog=max(0,w.t-eta[0]+dt-start)
                if task==5:backlog=max(0,backlog-t-.5*min(20,w.held))
        steps=w.record[-6:]
        delta=k.dist[first].get(steps[0][0],90)-k.dist[first].get(q,90) if steps else 0
        intent=0.8 if delta>=2 else .42 if delta>=0 else .20
        if g==task:
            reliability=.49*(cnt+1.3)/(max(strike,cnt)+1.45)+.45*intent+.13
            if dt<=2:reliability=max(reliability,.82)
        else:
            reliability=.42*(cnt+.45)/(max(strike,cnt)+1.4)+.37*intent+.04
            if w.t>=60:reliability*=min(1.,(cnt+1.5)*(32 if col else 17)/w.t)
            elif w.t<23:reliability*=.68
        if task==5 and w.hits[1]>0:
            reliability*=min(1.,(w.hits[2]+1.3)/(w.hits[1]+.5))
        if w.held>6 and len(w.where)<3 and dt>2:reliability*=.28
        reliability*=max(.12,min(1.,1.2-backlog*.068))
        if w.still>=4 and not (task==5 and t>0 and dt<=2):reliability*=.52
        if dt>=12:reliability*=.85
        speed=sum(w.movements[-32:])/(len(w.movements[-32:])+.01)
        lag=round(max(0,dt-2)*max(.09,.53-.53*speed)+min(2.5,backlog*.17))
        eta=max(dt+lag,t+1 if task==5 else 0)
        pref=4*reliability+.52*min(amount,5)+.26*min(cnt,5)-dt
        if task==3:pref+=.72*(23-t)
        else:pref+=2.5-.55*max(0,t-dt)
        proposals.append((pref,eta,j,task,reliability))
    if proposals:
        pref,n,j,h,p=max(proposals)
        if p>.16:return n,j,h,min(.988,p*(1.15 if variant%4==2 else 1.))

def advance(ts,n,work,j):
    if work==3:return feed(ts,j,n)
    if work==5:return stove(ts,j,23,n)
    return ticks(ts,n)

@lru_cache(65536)
def approx(k,pos,ts,n,eta,j,work):
    if n<=0:return 0.
    if eta<=0:
        if (ts[j]>20)==(work==3):
            if work==5 and ts[j]:return future(k,-1,pos,ts,n)
            nxt=advance(ts,0,work,j)
            return future(k,-1,pos,nxt,n-int(work==5))
        return future(k,-1,pos,ts,n)
    # Include at most one uncertain event, then return to the exact one-worker schedule.
    best=INF
    for b,t in enumerate(ts):
        if t>20:
            if j==b and work==3 and t==21:continue
            for goal,leg,src in via(k,-1,pos,k.onions,k.pots[b]):
                d=len(leg)
                y=feed(ts,b,d)
                if eta<=d:
                    y=feed(advance(ts,eta,work,j),b,d-eta)
                    val=future(k,-1,goal,y,n-int(work==5))
                else:val=approx(k,goal,y,n,eta-d,j,work)
                best=min(best,d+val)
        elif b!=j or work!=5:
            for goal,leg,go in servelegs(k,-1,pos,b):
                d=max(len(leg),t+1)+len(go)
                y=stove(ts,b,23,d)
                if eta<=d:
                    if j==b:continue
                    y=stove(advance(ts,eta,work,j),b,23,d-eta)
                    val=future(k,-1,goal,y,max(0,n-1-int(work==5)))
                else:val=approx(k,goal,y,n-1,eta-d,j,work)
                best=min(best,d+val)
    if best==INF:
        if work==5 and ts[j]<=20 or work==3 and ts[j]>20:
            y=advance(ts,eta,work,j)
            return eta+future(k,-1,pos,y,n-int(work==5))
        return future(k,-1,pos,ts,n)
    return best

def missions(k,b,s,h,ts,it,ignore):
    if h==9:
        for goal,r in delivery(k,b,s):yield 9,goal,r,-1,-1
        return
    if h==1:
        for c,v in it:
            if v==9:
                for x,r in journeys(k,s,b).get(c,()):
                    for goal,t in delivery(k,b,x):yield 9,goal,r+t,-1,c
    for j,u in enumerate(ts):
        task=3 if u>20 else 5
        if h not in (1,task):continue
        stock=tuple(c for c,v in it if v==task and c!=ignore)
        sources=((k.onions if task==3 else k.plates)+stock) if h==1 else ()
        for y,r,c in via(k,b,s,sources,k.pots[j]):
            if task==3:yield task,y,r,j,c
            else:
                if len(r)<=u:r=r[:-1]+(4,)*(1+u-len(r))+(5,)
                for goal,t in delivery(k,b,y):yield task,goal,r+t,j,c

def rate(k,ts,h,g,s,q,task,y,r,j,c,plan,left,variant):
    d=len(r)
    own=int(task in (9,5))
    aft=advance(ts,d,task,j)
    val=d+future(k,-1,y,aft,left-own)
    if plan is None or left<=1:return val
    eta,other,job,p=plan
    p=min(p,.90)
    if j==other and task==job and (job==5 or ts[j]==21):
        effective=r.index(5)+1 if h!=1 else r.index(5,r.index(5)+1)+1
        if effective<eta:loss=0.
        else:loss=9+(8 if g==job else 0)+(5 if effective-eta>4 else 0)
        return val+p*loss
    if eta<=d:
        u=advance(ts,eta,job,other)
        inc=advance(u,d-eta,task,j)
        cost=d+future(k,-1,y,inc,max(0,left-own-int(job==5)))
    elif j==other and job==3 and aft[j]<=20:
        cost=val
    else:
        cost=d+approx(k,y,aft,left-own,eta-d,other,job)
    return val+p*min(18.,max(-38.,cost-val))

def schedule(k,z,i,w,horizon,variant):
    s,q,h,g,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    left=1 if horizon<=49 else 2
    plan=forecast(k,z,i,w,variant) if variant%4!=3 else None
    block=q//4;paths=[]
    for b in [-1,block]:
        if b>=0 and (w.clash==0 and w.still<=1 and paths and min(paths)[1]==0):break
        for task,y,r,j,c in missions(k,b,s,h,ts,it,w.shelf):
            score=rate(k,ts,h,g,s,q,task,y,r,j,c,plan,left,variant)
            # Penalize imminent head-on collisions instead of treating the teammate as a permanent wall.
            route=s;tax=0.;occupied=0
            for l,a in enumerate(r[:10]):
                nxt=k.moves[route][a]
                if nxt//4==block:
                    occupied=1
                    tax+=max(.2,(1-l*.095))*(1.+min(w.still,12)*.78+3*w.clash+min(w.repeated,8)*.48)
                    if l==0 and w.clash:tax+=8.
                    break
                if l==0 and nxt//4==k.moves[q][q%4]//4 and nxt//4!=route//4:tax+=2.;occupied=1
                route=nxt
            score+=tax+len(r)*.036
            if j>=0 and h in (1,g) and task==g and g in (3,5) and w.held<12:
                if (g==3 and ts[j]==21 or g==5) and k.dist[k.pots[j]].get(q,99)<len(r) and not plan:score+=4.
            paths.append((score,occupied,r,c,task))
    if not paths or min(paths)[0]>=INF:
        if h not in (3,5):return
        stock=dict(it)
        for c in k.counters:
            if c in stock:continue
            for y,r in journeys(k,s,block).get(c,()):
                n=len(r);est=future(k,-1,y,ticks(ts,n),left)
                paths.append((est+1.5*n,0,r,c,2))
    if paths:return min(paths)


def run(e,z,w,horizon,variant):
    k=e.k;i=e.role;s=z[i];q=z[1-i]
    if w.clash and w.strike and w.clash<2 and w.still<3:
        w.sequence=()
        return 4
    if w.sequence and w.pos and not w.clash and w.pos[i]==s and w.pos[2:]==z[2:] and w.ending>w.t:
        a=w.sequence[0]
        if k.moves[s][a]//4!=q//4:
            w.sequence=w.sequence[1:]
            w.pos,_=step(k,z,*((4,a) if i else (a,4)))
            return a
    w.sequence=()
    if w.clash>=2 or w.same>=5 and w.last>=12 or w.turn>21:
        w.coupon=6
        return
    chosen=schedule(k,z,i,w,horizon,variant)
    if chosen is None:return
    r=chosen[2]
    a=r[0];d=k.moves[s][a]//4
    if w.clash and d==q//4:
        w.coupon=7
        return
    w.pos,_=step(k,z,*((4,a) if i else (a,4)))
    w.sequence=r[1:]
    w.ending=w.t+max(3,min(len(r),7))
    return a

def apply(e,o,prev,m,variant):
    if not hasattr(e,'watchpg24'):e.watchpg24=Watch()
    w=e.watchpg24;z=encode(e.k,o);i=e.role
    w.watch(e.k,z,i)
    a=None
    if w.t>=10 and not w.coupon:
        busy=w.hits[0]+2*w.hits[2]
        weak=w.since>=27 or busy*20<w.t or w.still>=9 or w.held>=30 or w.lock>=18
        if weak:w.drive=24
        if variant<4 or (variant<8 and w.drive) or (variant>=8 and w.drive and w.t>28):
            a=run(e,z,w,o['remaining'],variant)
    if a is None:
        w.sequence=()
        w.move=prev(e,o)
    else:
        e.uses24=getattr(e,'uses24',0)+1
        e.hits24=getattr(e,'hits24',0)+1
        w.move=enact(e,a)
    return w.move

def take(e,o,orig,last,mode):
    import express25
    express25.enable(e)
    return apply(e,o,lambda a,b:last.choose(a,b,orig),-1,mode)

