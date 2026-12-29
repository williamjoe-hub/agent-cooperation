from sidestep18 import detour
"""Event-level response options under contention, measured on development episodes."""
from tasks18 import features,walk,infer,choose,static
import numpy as np
from robust import journeys
from functools import lru_cache

def noisy(r,k,z,i,t,nets,m,old):
    if not r.life:
        x,b,f=features(k,z,i,r,t)
        s=z[i]
        v=infer(nets[0],x)
        if len(nets)>1:v=(v+infer(nets[1],x))*.5
        score=b+v
        if not hasattr(r,'rng'):r.rng=np.random.default_rng(11372+37*i+985*s)
        temp={10:1,11:.6,12:.25,13:.7,14:.45,15:.75,16:.55,17:1.,18:.25,19:.6}.get(m,.66)
        score=score+r.rng.gumbel(size=len(b))*temp
        for j in range(15):
            if b[j]<-90:continue
            a=walk(k,s,z[4],j,f[j])
            if a==old:score[j]+={13:1.6,14:3.,15:4.5,16:5.5,17:2.5,18:3.5,19:2.}.get(m,0)
            if r.repeat>=2 or r.stall>=2:
                if a==r.last and not(z[i+2]==5 and 0<min(z[4])<=20 and r.freeze<18):
                    score[j]-=min(14,1.25*max(r.stall,r.repeat))
        r.job=int(score.argmax());r.cell=f[r.job];r.life=11 if r.job<10 else 1
        if m in (16,17,18,19):r.life=min(r.life,2)
    r.life-=1
    return walk(k,z[i],z[4],r.job,r.cell)

def route(e,r,k,z,i,t,m,nets,old,obs):
    if m<20:
        if m in (10,11,12):return noisy(r,k,z,i,t,nets,m,None)
        a=old(e,obs)
        b=noisy(r,k,z,i,t,nets,m,a)
    else:
        a=old(e,obs)
        if m<40:b=solo(r,k,z,i,t,m,a)
        elif m<60:b=detour(r,k,z,i,t,m,a)
        else:b=expert(r,k,z,i,t,m,a,nets)
    if b is None or b==a:return a
    r.touch+=1;r.decisions+=1
    e.response.reset_motion();e.exchange.clear()
    return b

def solo(r,k,z,i,t,m,a):
    s,q,h,y,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    weak=(r.held>=16 or r.drops>r.loads+1 or r.n>=50 and r.loads+r.plated+r.peer_orders<r.n*.02)
    ready=min(ts)
    if m in (20,21,22):
        if not weak and r.freeze<15 and r.repeat<2:return
    if m in (23,24,25) and not (r.held>=24 or r.flat>23 or r.repeat>=3 or r.overdue>=22 or r.pause18>=92):return
    if m in (29,30,31) and r.error()<.38:return
    if m in (32,33,34) and not (r.flat>17 or r.overdue>=18 or r.freeze>=18 or r.stall>=5):return
    if m in (35,36,37) and not (r.flat>=30 or r.overdue>=26 or r.freeze>=25 or r.stall>=8):return
    variant=(m-20)%3
    key=s//4,q//4,h,y,ts,tuple(it)
    if not hasattr(r,'trips'):r.trips={}
    if r.flat<2:r.trips.clear()
    r.trips[key]=r.trips.get(key,0)+1
    visit=r.trips[key]
    reach=journeys(k,s,q//4)
    paths={c:choices[0][1] for c,choices in reach.items()}
    d={c:len(p) for c,p in paths.items()}
    fresh=[p for p,u in zip(k.pots,ts) if u>20]
    hot=[p for p,u in zip(k.pots,ts) if u<=20]
    turn=dict(zip(k.pots,ts))
    def choose(cells,score=None):
        c=min((f for f in cells if f in paths),key=score or d.get,default=None)
        if c is not None:return paths[c][0]
    def direct(cells):
        if cells:
            f=min(cells,key=lambda f:k.dist[f][s])
            return k.first[f][s]
    def discard():
        return choose([f for f in k.counters if f not in it])
    def escape():
        if not hasattr(r,'rng'):r.rng=np.random.default_rng(6141+s+i)
        options=[l for l,v in enumerate(k.moves[s][:4])if v//4 not in (s//4,q//4)]
        if options:return int(r.rng.choice(options))
    if visit>2 and r.flat>15 and visit%3:
        if variant==0:return escape()
        if variant==1:return
    if h==9:return choose(k.goals) if any(g in paths for g in k.goals) else direct(k.goals)
    if h==3:
        if not fresh or ready==0 and r.overdue>=18 and (y!=5 or r.held>=22):
            if len(it)<4 and any(b in paths for b in k.plates):return discard()
        if fresh:
            u=choose(fresh,lambda p:d[p]+(turn[p]-21)*(6 if variant else 10)+.65*k.pot_cost[p])
            if u is not None:return u
            if r.flat>=20 and len(it)<3 and r.stall>=3:return discard()
            return direct(fresh)
    if h==5:
        if hot:
            u=choose(hot,lambda p:max(d[p],turn[p]+1)+.25*k.pot_cost[p])
            if u is not None:return u
            return direct(hot)
        if r.freeze>=10 and len(it)<4:return discard()
    if h==1:
        if 9 in it.values():return choose([f for f in it if it[f]==9])
        take=[*k.onions,*[c for c,u in it.items() if u==3]]
        plate=[*k.plates,*[c for c,u in it.items() if u==5]]
        if hot and (y!=5 or r.held>17 or r.overdue>10 or not fresh) and (ready<=10 or not fresh or variant==0):
            u=choose(plate)
            if u is not None:return u
            if r.stall>=2 or r.repeat>=2:return escape()
            return direct(plate)
        if fresh:
            u=choose(take,lambda c:d[c]-(2 if c in it else 0))
            if u is not None:return u
            return direct(take)
    if r.repeat>=2:return escape()

def expert(r,k,z,i,t,m,a,nets):
    if 72<=m<=89:
        state = r.flat>=16 or r.overdue>=16 or r.freeze>=15 or r.stall>=5 or r.held>=20 or r.since16>=42
        z0=r.pause18>=80 or r.flat>=24 or r.overdue>=25 or r.freeze>=21 or r.repeat>=4 or r.since16>=64
        if not hasattr(r,'flags'):r.flags=0
        if m in (72,73,74,75,80,81,82,83):
            if state:r.flags=24
        elif z0:r.flags=34
        if r.flags:r.flags-=1
        if not r.flags and not r.life:return
        if z[i+2]==9 and r.stall<4 and r.repeat<=3:
            r.life=0;return
        if m%4==0:b=choose(r,k,z,i,t,nets,5,a)
        elif m%4==1:b=choose(r,k,z,i,t,nets,4,a)
        elif m%4==2:b=noisy(r,k,z,i,t,nets,14,a)
        else:b=noisy(r,k,z,i,t,nets,16,a)
        if m>=80:r.life=min(3,r.life)
        return b
    opt=(m-60)%6
    if opt==0:opt=4
    trigger= (r.freeze>=17 or r.repeat>=3 or r.flat>=19 or r.overdue>=20 or r.stall>=5)
    if opt in (3,4,5) and not trigger and not r.life and not getattr(r,'bonus',0):return
    if opt>=3:
        r.bonus=9 if trigger else max(0,getattr(r,'bonus',0)-1)
    b=noisy(r,k,z,i,t,nets,{1:14,2:16,3:11,4:14,5:16}[opt],a)
    r.life=min(5,r.life)
    return b
