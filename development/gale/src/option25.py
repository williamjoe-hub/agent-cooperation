"""Closed-loop variable-duration actor trained in a population of independent learners."""
from functools import lru_cache
from typing import NamedTuple
import numpy as np
class Path(NamedTuple):
    end:int=-1
    d:int=90
    first:int=4
class Job(NamedTuple):
    c:int=0
    goal:int=0
    task:int=0
    source:int=0
    end:int=-1
    d:int=999
    dt:int=999
    price:int=999
    a:int=4
    avoid:int=0
    save:int=0
    wait:int=0
NONE=Job()
FAR=Path()
@lru_cache(4096)
def paths(k,s,block=0):
    turns=(-k.w,k.w,1,-1)
    queue=[(s,1,5)];visited={s}
    result={}
    for u,d,first in queue:
        cell=u//4+turns[u%4]
        if cell not in k.floor and cell not in result:result[cell]=Path(u,d,first)
        for a,v in enumerate(k.moves[u][:4]):
            if v//4==block or v in visited:continue
            visited.add(v)
            queue.append((v,d+1,a if d==1 else first))
    return result
@lru_cache(2048)
def closest(k,s):
    p=paths(k,s)
    return tuple(min((p.get(c,FAR).d for c in group),default=90)
            for group in (k.onions,k.plates,k.goals)) + tuple(p.get(c,FAR).d for c in k.pots)+(90,)*(2-len(k.pots))
def dest(k,s,cells,b=0):
    p=paths(k,s,b)
    return min(cells,key=lambda c:p.get(c,FAR).d)
@lru_cache(4096)
def link(k,c,x):
    return min((paths(k,s).get(x,FAR).d for s in k.moves if s//4+(-k.w,k.w,1,-1)[s%4]==c),default=90)
@lru_cache(36000)
def after(ts,j,d):
    return tuple((19 if p==21 else p-1 if p>20 else 23) if a==j else p if p>20 else max(0,p-d) for a,p in enumerate(ts))
@lru_cache(60000)
def level(k,s,ts,n):
    if n<=0:return 0
    if s<0:return 600
    ans=600
    for j,p in enumerate(ts):
        for c in k.onions if p>20 else k.plates:
            a=paths(k,s).get(c)
            if a is None:continue
            r=paths(k,a.end).get(k.pots[j])
            if r is None:continue
            d=a.d+r.d;end=r.end
            if p<=20:
                g=paths(k,end).get(dest(k,end,k.goals))
                if not g:continue
                d=max(d,p+1)+g.d;end=g.end
            ans=min(ans,d+level(k,end,after(ts,j,d),n-int(p<=20)))
    return ans
@lru_cache(2048)
def boardinfo(k):
    return tuple(sorted(k.counters)),set(k.counters),set(k.goals)
def jobs(k,z,i,t):
    s,q,h,g,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    n=1 if 400-t<=53 else 2
    counters,shelves,goals=boardinfo(k)
    menu=[NONE]*9
    stock=dict(items)
    def offer(v,cur):
        old=menu[v]
        if cur.price<old.price or (cur.price==old.price and cur.dt<old.dt):menu[v]=cur
    for blocked in (0,1):
        b=q//4 if blocked else 0
        p=paths(k,s,b)
        def consider(j,c):
            pot=k.pots[j];timer=ts[j];task=3 if timer>20 else 5
            if h!=1 and h!=task:return
            first=c or pot
            r=p.get(first)
            if r is None:return
            to=paths(k,r.end).get(pot) if c else r
            if to is None:return
            d=to.d+(r.d if c else 0)
            f=to.end;w=0
            if task==5:
                w=max(0,timer+1-d);d+=w
                a=paths(k,f).get(dest(k,f,k.goals))
                if a is None:return
                d+=a.d;f=a.end
            v=d+level(k,f,after(ts,j,d),n-int(task==5))-int(c in shelves)
            offer(j+2*blocked,Job(first,pot,task,c,f,r.d,d,v,r.first,b,0,w))
        if h==1:
            for j,u in enumerate(ts):
                for a in k.onions if u>20 else k.plates:consider(j,a)
        elif h in (3,5):
            for j in range(len(ts)):consider(j,0)
        def serve(c):
            entry=c or dest(k,s,k.goals,b)
            a=p.get(entry)
            if a is None:return
            f=a.end;d=a.d
            if c:
                r=paths(k,f).get(dest(k,f,k.goals))
                if r is None:return
                d+=r.d;f=r.end
            v=d+level(k,f,after(ts,-1,d),n-1)
            offer(4,Job(entry,0,9,c,f,a.d,d,v,a.first,b))
        if h==9:serve(0)
        if h==1:
            for c,item in sorted(items):
                if item==9:serve(c)
                for j,u in enumerate(ts):
                    if item==(3 if u>20 else 5):consider(j,c)
        if blocked:
            for j in (0,1):
                if menu[j+2].c==menu[j].c and menu[j+2].a==menu[j].a:menu[j+2]=NONE
            continue
        if h==9:continue
        src=dest(k,s,k.onions) if h==1 else 0
        near=p.get(src) if src else None
        x=near.end if near else s
        if h in (1,3):ps=paths(k,x)
        for c in counters:
            if c in stock or c not in p:continue
            if h in (3,5):
                v=p[c];j=0 if h==5 else 1
                score=v.d+closest(k,v.end)[j]
                if score<menu[5].price or score==menu[5].price and v.d<menu[5].dt:
                    menu[5]=Job(c,0,2,0,v.end,v.d,v.d,score,v.first)
            if h not in (1,3) or c not in ps:continue
            r=ps[c];cl=closest(k,r.end)
            best=max(cl[3+j]-link(k,c,pot) for j,pot in enumerate(k.pots))
            if best<3:continue
            dist=r.d+(near.d if near else 0)
            entry=src or c
            offer(6,Job(entry,c,2,src,r.end,p[entry].d,dist,dist+cl[0]-best,p[entry].first,0,best))
    return menu

def adjacent(k,s,c):
    for a,v in enumerate(k.moves[s][:4]):
        if v//4==c:return a
    return -1
def degree(k,s):return sum(v//4!=s//4 for v in k.moves[s][:4])
class Memory:
    def __init__(self):
        self.t=0;self.last=4;self.prev=None
        self.still=[0]*2;self.hold=[0]*2;self.fed=[0]*2;self.served=[0]*2
        self.total=[[0]*7 for _ in range(2)]
        self.since=self.jam=self.blocked=self.press=self.age=self.inactive=0
        self.option=-1;self.job=NONE;self.tick=0
    def observe(self,k,y,i,t):
        z=self.prev;self.prev=y;self.t=t
        if z is None:return
        s=z[i];q=z[1-i];a=self.last;self.since+=1
        for v in (0,1):
            j=i^v;u=z[j];h=z[2+j];b=y[2+j]
            moved=u//4!=y[j]//4
            self.still[v]=0 if moved else self.still[v]+1
            self.hold[v]=self.hold[v]+1 if h==b else 0
            arr=self.total[v];arr[6]+=int(moved)
            if h==b:continue
            c=u//4+(-k.w,k.w,1,-1)[u%4]
            station=c in k.pots
            goal=c in k.goals
            arr[0]+=int(b==3);arr[1]+=int(b==5);arr[2]+=int(h==3 and station)
            arr[3]+=int(b==9 and station);arr[4]+=int(h==9 and goal)
            arr[5]+=int(h!=1 and c in k.counters)
            if station or goal:self.since=0
            if v==1 and station:
                j=k.pots.index(c)
                if h==3:self.fed[j]+=1
                if h==5:self.served[j]+=1
        hit=k.moves[s][a]//4!=y[i]//4
        self.blocked=self.blocked+1 if hit else 0
        self.jam=min(6,self.jam+2) if hit else max(0,self.jam-1)
        self.age=self.age+1 if s==y[i] and y[2+i]==z[2+i] else 0
        self.press=8 if hit else max(0,self.press-1)
        self.inactive=self.inactive+1 if self.since>15 else 0
        if self.restart(z,y,i,t):self.option=-1
    def restart(self,z,y,i,t):
        return (z[2+i]!=y[2+i] or self.blocked or self.option>=7 or t-self.tick>=17 or
                self.job.avoid and z[1-i]//4!=y[1-i]//4 and t-self.tick>=2 or self.age>=6 and self.last!=4)


def view(k,z,i,t,m,menu):
    s,q,h,g,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    need=sum(max(0,p-20)for p in ts);left=min(ts);busy=sum(p<=20 for p in ts)
    stock=[v for c,v in it]
    scores=[999]*5
    for v,u in enumerate(menu[:5]):
        if not u.c:continue
        p=u.price
        if t>337 and u.task==5 and u.dt<=400-t:p-=4
        if u.task==9:p-=14
        if k.moves[s][u.a]//4==q//4:p+=14 if m.blocked else 3+min(7,m.still[1])
        if 2<=v<4:p+=1
        if u.task==5 and g==5 and busy==1 and m.hold[1]<19:p+=9
        if u.task==3 and g==3 and need==1 and m.hold[1]<15:p+=8
        if u.task==5 and g!=5 and u.wait and need and m.total[1][2]>0:p-=min(5,u.wait)
        scores[v]=p
    best=min(scores);active=best!=999
    near=adjacent(k,s,q//4)
    f=[i,len(ts)==2,(400-t)*.0025,t>344,t>370,t<30,need/6,busy*.5,left/23,left==0,need==1,need==0,busy==1]
    f.extend(u==v for u in (h,g) for v in (1,3,5,9))
    f.extend(min(2,stock.count(x))*.5 for x in (3,5,9))
    for u in (s,q):
        f.extend(u%4==a for a in (0,1,2,3))
        f.append(degree(k,u)*.25)
        cl=closest(k,u)
        f.extend(min(18,v)*.065 for v in cl[:3])
        f.extend(v<=2 for v in cl[:3])
    f.extend((near>=0,near==s%4,k.moves[q][q%4]//4==s//4,
              min(m.blocked,3)/3,m.jam/6,min(m.since,36)/36,min(m.age,8)*.125,
              min(m.inactive,30)/30,m.press*.125,min(40,t)*.025))
    scale=1/max(35,t)
    for a in (0,1):
        f.extend((min(1,m.hold[a]*.045),min(1,m.still[a]*.1)))
        f.extend(min(1.7,m.total[a][v]*scale*(1 if v==6 else 15 if v in (0,2) else 28))for v in range(7))
    for j in (0,1):
        p=ts[j] if j<len(ts) else 24
        c=k.pots[j if j<len(ts) else 0]
        u=paths(k,s).get(c,FAR);r=paths(k,q).get(c,FAR)
        f.extend((p==0,p==21,p==22,p==23,p<=20,min(20,p)*.05,min(u.d,18)*.07,min(r.d,18)*.07,
                  u.d<=r.d,r.d<=2,u.d<=2,min(2.,scale*30*m.fed[j]),min(2.,scale*40*m.served[j])))
        if j<len(ts) and u.end>=0:f.extend(min(20,b)*.06 for b in closest(k,u.end)[:3])
        else:f.extend((0,0,0))
        f.extend((p<=20 and r.d+3>=p,p<=20 and u.d+3>=p))
    f.extend((active,best>=400-t,min(145,best)*.008))
    prior=[-1.e5]*9
    for v,u in enumerate(menu[:7]):
        if not u.c:
            f.extend((0,)*14)
            continue
        hit=k.moves[s][u.a]//4==q//4
        if v<5:prior[v]=-.28*min(23,scores[v]-best)
        elif v==5:prior[v]=-4.25 if active else 0.
        elif need>0 and stock.count(3)<3:prior[v]=-4.55+.21*min(10,u.save)
        f.extend((1,u.task==3,u.task==5,u.task==9,u.d*.05,u.dt*.035,min(22,u.wait)*.05,hit,
                  k.moves[s][u.a]//4==k.moves[q][q%4]//4,u.a==5,u.c in k.counters,
                  min(15,paths(k,q).get(u.c,FAR).d)*.075,
                  u.save*.1 if v==6 else 0 if v==5 else min(1.8,max(0.,(scores[v]-best)*.09)),
                  v<5 and scores[v]==best))
    if near>=0 or m.press or not active or m.since>=18:
        prior[7]=0. if not active and not menu[5].c else -.8 if m.blocked>=2 else -3.2
        if active and h in (9,5) and near<0:prior[7]=-5.2
    if m.press or m.blocked or (not active and not menu[5].c) or m.since>=23:
        prior[8]=-1.15 if m.blocked==1 else -3.8
    return f,prior

def escape(k,s,q,m,t,prefer):
    l=adjacent(k,s,q//4)
    if l>=0 and m.blocked==1 and q%4!=l:return 4
    moves=[]
    for j,v in enumerate(k.moves[s][:4]):
        if v//4 in (s//4,q//4):continue
        score=3*degree(k,v)+(7 if prefer and j==s%4 else 0)+(t//5+j)%4
        moves.append((-score,j))
    return min(moves)[1] if moves else 4
def control(k,z,i,t,m):
    s,q=z[i],z[1-i]
    if m.option==7:return escape(k,s,q,m,t,t%3==0)
    if m.option==8:return 4
    if 9<=m.option<13:return m.option-9
    u=m.job
    if not u.c:return -1
    if u.source and u.c in k.counters and u.c not in dict(z[5]):return -1
    if not u.source and u.task==2 and u.c in dict(z[5]):return -1
    if u.goal in k.pots and (z[4][k.pots.index(u.goal)]>20)!=(u.task==3):return -1
    b=u.avoid if u.avoid!=s//4 else 0
    r=paths(k,s,b).get(u.c)
    if not r:return -1
    if r.first==5 and u.c in k.pots and u.task==5 and z[4][k.pots.index(u.c)]>0:return 4
    return r.first

@lru_cache(12)
def load(path,name):
    with np.load(path,allow_pickle=False)as a:
        return tuple(np.ascontiguousarray(a[name+'_'+k],dtype='f')for k in 'AaBbCc')
def compute(f,h,net):
    A,a,B,b,C,c=net
    x=np.zeros(len(A),'f');x[:len(f)]=f
    p=np.asarray(h,'f')
    logits=(np.tanh(np.tanh(x@A+a)@B+b)@C+c)[:len(p)]+p
    return int(np.argmax(logits))
def choose(k,z,i,m,net,debug=None):
    t=m.t
    a=-1 if m.option<0 else control(k,z,i,t,m)
    if a>=0:return a
    menu=jobs(k,z,i,t)
    f,h=view(k,z,i,t,m,menu)
    if hasattr(m,'extend'):m.extend(k,z,i,menu,f,h)
    opt=compute(f,h,net)
    m.job=menu[opt];m.option=opt;m.tick=t
    if hasattr(m,'prevOpt'):m.prevOpt=opt;m.prevTarget=m.job.c
    if debug is not None:debug(f,h,opt,menu)
    a=control(k,z,i,t,m)
    return a if a>=0 else escape(k,z[i],z[1-i],m,t,True)

