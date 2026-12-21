"""A second response model for partners who defer service to the nearest cook."""
from functools import lru_cache
from core import Controller, PROFILES
from robust import _view
from dynamics import step
import numpy as np

@lru_cache(2)
def load(path):
    with np.load(path,allow_pickle=False) as d:
        out={}
        for n in (k[5:] for k in d if k.startswith("board")):
            out[tuple(map(tuple,d["board"+n].tolist()))]=(int(d["profile"+n]),(d["key"+n],d["a"+n],d["q"+n]),int(d['route'+n]))
        return out

@lru_cache(65536)
def anticipate(k,z,j,model):
    s,q,h,g,ts,loose=z[j],z[1-j],z[j+2],z[3-j],z[4],z[5]
    d=k.dist
    need=[p for p,t in zip(k.pots,ts) if t>20]
    busy=[p for p,t in zip(k.pots,ts) if t<=20]
    time=dict(zip(k.pots,ts))
    threshold,bias,progress=PROFILES[model]
    if h==9:dest=min(k.goals,key=lambda c:d[c][s])
    elif h==3 and need:dest=min(need,key=lambda p:d[p][s]+progress*(time[p]-21)+bias*k.pot_cost[p])
    elif h==5 and busy:
        dest=min(busy,key=lambda p:max(time[p]+1,d[p][s])+.1*time[p])
        if time[dest] and k.first[dest][s]==5:return 4
    elif h==5 or h==3 and g not in (1,5):
        dest=min((c for c in k.counters if c not in dict(loose)),key=lambda c:d[c][s],default=None)
    elif h==3:
        dest=min(busy,key=lambda p:time[p]+.5*d[p][s])
        if d[dest][s]<=3:return 4
    else:
        dest=None
        has=int(g==5)
        cand=[]
        if len(busy)>has:
            eta=min(ts)
            p=k.pots[ts.index(eta)]
            for c in k.plates+tuple(c for c,v in loose if v==5):
                for order,pose in enumerate((q,s)):
                    if not order and g!=1:continue
                    dt=d[c][pose]+k.link[c,p]
                    if eta==0 or not need or threshold>=0 and eta<=dt+threshold:cand.append((dt,order,c))
            if cand:
                _,us,c=min(cand)
                if us:dest=c
                elif len(busy)>1 and not has and max(ts)<=7:
                    dest=min((v for v in cand if v[1]),default=(0,0,None))[2]
        if dest is None and (need or has or cand):
            dest=min(k.onions+tuple(c for c,v in loose if v==3),key=lambda c:d[c][s]+.45*min(k.link[c,p] for p in need or busy),default=None)
    return k.first[dest][s] if dest is not None else 4

def find(table,k,z,i,model,encode,limit):
    keys,action,value=table
    j=1-i
    best=-1
    moves=[]
    queue=[(z,(),0)]
    seen={z}
    count=0
    found=12
    for state,path,r in queue:
        size=len(path)
        if size>found+1 or count>=limit:break
        count+=1
        if path:
            code=encode(state,i)
            if code<0:continue
            at=keys.searchsorted(np.uint64(code))
            if at<len(keys) and int(keys[at])==code:
                score=r+float(value[at])*.991**size
                if score>best:
                    best=score;moves=path
                found=min(found,size)
                continue
        b=anticipate(k,state,j,model)
        for a in (5,0,1,2,3,4):
            if a<4 and k.moves[state[i]][a]==state[i]:continue
            nxt,served=step(k,state,*((b,a) if i else (a,b)))
            if nxt in seen or a==5 and (nxt[i+2]==state[i+2] or state[i+2]==9 and not served):continue
            seen.add(nxt)
            queue.append((nxt,path+((state,a),),r+served*.991**size))
    return list(reversed(moves))

def proposal(actor,z,remaining,encode):
    model,table,mode=actor.coop
    alt=actor.generic
    i=actor.i
    k=actor.k
    j=1-i
    if not hasattr(actor,'mass8'):
        actor.mass8=actor.err8=0
        actor.old8=None
        actor.pending8=[]
    if actor.old8 is not None:
        b=anticipate(k,actor.old8,j,model)
        u,_=step(k,actor.old8,*((b,actor.last) if i else (actor.last,b)))
        actor.mass8=.991*actor.mass8+1
        actor.err8=.991*actor.err8+int(u[j]!=z[j] or u[2+j]!=z[2+j])
    actor.old8=z
    if actor.mass8<9:return None
    e=actor.err8/actor.mass8
    rate=min(actor.scores)/max(actor.acc,1)
    if mode in (1,2,3,4,5,6):
        if rate<.095 or rate<e-.015 and rate<.20:return None
        if mode in (1,4) and not (e<.275 and e<rate-.014):return None
        if mode in (2,5) and not (e<.39 and e<rate+.032):return None
    if actor.visits.get(z,0)>3 or remaining<9:return None
    code=encode(z,i)
    if code<0:return None
    keys,acts,q=table
    p=keys.searchsorted(np.uint64(code))
    if p<len(keys) and int(keys[p])==code:
        actor.pending8.clear()
        return int(acts[p])
    if mode in (4,5,6):return None
    if actor.pending8 and actor.pending8[-1][0]!=z:actor.pending8.clear()
    if not actor.pending8:
        actor.pending8=find(table,k,z,i,model,encode,69)
    if actor.pending8:return actor.pending8.pop()[1]
    return None
