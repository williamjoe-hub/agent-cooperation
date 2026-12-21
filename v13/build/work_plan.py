"""Estimate a partner's next job, then search over compatible task sequences."""
from functools import lru_cache
from team import _choices,_progress
from dynamics import step
from cross import predict
from service8 import anticipate
from robust import intent
from heapq import nlargest
@lru_cache(65536)
def nextacts(k,z,j):
    return (predict(k,z,j,0),predict(k,z,j,1),anticipate(k,z,j,0),anticipate(k,z,j,2),
            anticipate(k,z,j,3),anticipate(k,z,j,5),intent(k,z,j,1),intent(k,z,j,4),intent(k,z,j,2))
def group(z,j):
    x=z[j+2]
    if x==1:return 1 if min(z[4])<=20 else 0
    if x==3:return 2
    if x==5:return 3
    return 4
def learn(r,k,z,i):
    j=1-i
    if not hasattr(r,'old'):
        r.quality=[[.0]*9 for j in range(6)]
        r.plan=[]
    else:
        old=r.old
        row=r.quality[group(old,j)]
        allr=r.quality[-1]
        for n,u in enumerate(nextacts(k,old,j)):
            dest=k.moves[old[j]][u]
            correct=dest%4==z[j]%4 and (dest==z[j] or dest//4==old[i]//4) and ((z[j+2]==old[j+2])or u==5)
            row[n]=.976*row[n]+int(correct)
            allr[n]=.995*allr[n]+int(correct)
    r.old=z
def policies(r):
    return tuple(max(range(9),key=lambda t:row[t]+.054*r.quality[-1][t]-.00001*t) for row in r.quality[:5])
@lru_cache(16384)
def options(k,z,i,model):
    j=1-i
    out=[]
    for u,d,both in _choices(k,z):
        if len(both)>21:continue
        state=z
        err=0
        for n,acts in enumerate(both):
            typ=group(state,j)
            b=nextacts(k,state,j)[model[typ]]
            a=acts[j]
            w=k.moves[state[j]]
            dist=0 if a==b else (.2 if w[a]//4==w[b]//4 else 1)
            if a!=b and (a==5 or b==5):dist+=1.35
            err+=dist
            state,_=step(k,state,*acts)
        out.append((u,d,both,err))
    return out
@lru_cache(8192)
def plan(k,i,z,pr,h,cost,width):
    beam=[(z,0,0,0.,())]
    best=-1.e6;chosen=()
    seen={}
    for depth in range(17):
        pool={}
        for state,t,n,err,first in beam:
            for u,d,moves,conflict in options(k,state,i,pr):
                dt=len(moves)
                end=t+dt
                orders=n+d
                penalty=err+cost*conflict*(1 if t<12 else .67 if t<27 else .38)
                # Compare task value after the next actual interaction.
                gain=orders*41+4.3*_progress(k,u,2)-end-penalty
                link=first or moves
                if end>=h:
                    if gain>best:best=gain;chosen=link
                elif gain>seen.get(u,-1e8):
                    seen[u]=gain
                    pool[u]=(gain,(u,end,orders,penalty,link))
        if not pool:break
        beam=[x[1]for x in nlargest(width,pool.values(),key=lambda x:x[0])]
        if depth==16 and not chosen:chosen=beam[0][-1]
    return chosen
def assign(r,k,z,i,h,m):
    learn(r,k,z,i)
    if r.n<13 or r.error()<.158 or h<40:return
    if r.dry>=20 or r.since>56 or r.hand>=22 or r.error()>.44:return
    q=r.plan
    if q:
        u,a=q[-1]
        if u[i]!=z[i] or u[2:]!=z[2:] or k.moves[z[i]][a]//4==z[1-i]//4:q.clear()
    if not q:
        pr=policies(r)
        horizon,cost,width={20:(40,2.,6),21:(45,4.5,5),22:(60,1.25,8),23:(36,6.,5)}[m]
        moves=plan(k,i,z,pr,min(horizon,h),cost,width)
        u=z
        for pair in moves[:7]:
            q.append((u,pair[i]))
            u,d=step(k,u,*pair)
        q.reverse()
    if q:return q.pop()[1]

