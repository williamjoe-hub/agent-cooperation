"""Within-episode mixture of partner models fitted separately by task."""
from functools import lru_cache
from dynamics import step
from cross import predict,Cross,serve,retreat
from service8 import anticipate
from robust import intent

def bucket(z,j):
    h=z[2+j]
    return (0 if min(z[4])>20 else 1) if h==1 else (2 if h==3 else (3 if h==5 else 4))

@lru_cache(98304)
def model(k,z,j,m):
    if m<3:return predict(k,z,j,m)
    if m<9:return anticipate(k,z,j,m-3)
    if m<15:return intent(k,z,j,m-9)
    return 4

def learn(a,z):
    k,i=a.k,a.i
    j=1-i
    if not hasattr(a,'task_err'):
        a.task_err=[[float(v)*.0001 for v in range(16)]for _ in range(5)]
        a.err=[0.]*16
        a.mass=0.;a.queue11=[]
    else:
        old=a.state11
        row=a.task_err[bucket(old,j)]
        err={}
        for m in range(16):
            b=model(k,old,j,m)
            if b not in err:
                nxt,_=step(k,old,*((b,a.past11)if i else(a.past11,b)))
                err[b]=int(nxt[j]!=z[j] or nxt[j+2]!=z[j+2])
            a.err[m]=a.err[m]*.99+err[b]
            row[m]=row[m]*.973+err[b]
        a.mass=a.mass*.99+1.
    a.state11=z

def profile(a,weight):
    return tuple(min(range(16),key=lambda m:r[m]+weight*a.err[m])for r in a.task_err)

@lru_cache(32768)
def rollout(k,i,state,goal,limit,pr):
    j=1-i
    path=[];n=0;blocked=None;idle=0
    route=k.first[goal] if goal is not None else None
    if goal in k.pots and state[2+i]==5:
        route=serve(k,goal,state[i],state[4][k.pots.index(goal)])
    for tick in range(limit):
        s,q=state[i],state[j]
        act=route[s] if route is not None else 4
        b=model(k,state,j,pr[bucket(state,j)])
        pos=k.moves[q][b]//4
        if act<4:
            if blocked is not None:
                alt=k.detour(s,blocked,goal)
                if alt>=0:act=alt
            own=k.moves[s][act]//4
            if own==pos or own==q//4 and pos==s//4:
                blk=q//4 if pos==s//4 else pos
                alt=k.detour(s,blk,goal)
                if alt>=0:
                    act=alt;blocked=blk
                elif own==q//4:act=retreat(k,s,q//4)
                else:act=4
        path.append((state,act))
        nxt,r=step(k,state,*((b,act)if i else(act,b)))
        n+=r
        if nxt[i+2]!=state[i+2]:state=nxt;break
        idle=idle+1 if nxt[i]==s else 0
        state=nxt
        if idle>=3 and not (goal in k.pots and state[i+2]==5 and min(state[4])<=20):break
    return state,n,path

class Adaptive(Cross):
    @staticmethod
    def walk(k,i,style,stage,state,g,limit):
        return rollout(k,i,state,g,limit,style)

@lru_cache(4096)
def solve(k,i,z,pr,h,variant):
    a=Adaptive(0,i)
    a.k=k
    a.horizon,a.beam,a.preference,a.stage=[(55,6,.007,False),(77,9,.003,True),(45,5,.012,False)][variant]
    a.terminal=.93;a.cost=.025;a.style=pr
    return a.search(z,h)

def action(a,z,h,call,m):
    k,i=a.k,a.i
    learn(a,z)
    er=min(a.err[:3])/max(1,a.mass)
    if a.mass<9 or er<.13 and m not in (4,5,6) or h<18 or a.mass>15 and min(a.err)>.46*a.mass:
        a.queue11.clear()
        a.past11=call(a,z,h)
        return a.past11
    pr=profile(a,.16 if m in (1,4,7) else .035)
    if a.queue11:
        u,b=a.queue11[-1]
        if u!=z and (u[i]!=z[i] or u[2:]!=z[2:] or k.moves[z[i]][b]//4==z[1-i]//4 or m==7):
            a.queue11.clear()
    if not a.queue11:
        a.queue11=list(reversed(solve(k,i,z,pr,min(78,h),(m-1)%3)))
    if not a.queue11:
        a.past11=call(a,z,h)
        return a.past11
    a.reset_motion()
    a.past11=a.last=a.generic.last=a.queue11.pop()[1]
    return a.past11


