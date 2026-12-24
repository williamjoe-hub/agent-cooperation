"""Within-episode adaptation by layout, partner motion and current task."""
from switch14 import Match,actor
from chef15 import features,weights
from chef14 import features as original
from release15 import blocked
from dynamics import encode
from work13 import area
from transfer8 import eligible
import numpy as np

def load(path):
    tables={}
    general={}
    with np.load(path,allow_pickle=False) as d:
        for key in d.files:
            if key.startswith("board"):
                i=key[5:]
                tables[tuple(map(tuple,d[key]))]=(int(d["mode"+i]),weights(d["actor"+i]))
            if key.startswith("region"):
                zone=int(key[6:])
                general[zone]=(int(d["task"+str(zone)]),weights(d[key]))
    return tables,general

def select(e,obs,table):
    public,general=table
    board=tuple(map(tuple,obs["objects"]))
    if board in public:return public[board]
    if e.response.unseen and eligible(e.k):
        return general.get(area(e.k),(30,None))

def decide(e,r,z,t,code,model):
    if r.n<12 or t>=379:return
    k,i=e.k,e.role
    if r.idle>=12 or hasattr(r,"excursion"):
        move=blocked(r,z,k,i)
        if move is not None:return move
    if code==30:return
    if r.error()<(.16 if code==11 else .212):return
    if code in (31,33):
        # On a new layout keep the previous route except for bounded recovery windows.
        r.cold=getattr(r,'cold',0)+1 if min(z[4])==0 else 0
        if not hasattr(r,'until'):r.until=0
        if t>r.until+8:
            jam=r.stall>=5 or r.repeat>=3 or r.freeze>=19 or r.quiet>=31
            food=r.cold>=17 and z[3-i]!=5 and z[2+i] in (1,3)
            if jam or (code==33 and food):r.until=t+18
        if t>=r.until:return
    else:
        if r.amber:
            r.amber-=1
            return
        if r.freeze>=32 or r.quiet>=40:
            if r.mode:r.amber=15
            return
    x,bias=features(k,z,i,r,t)
    score=actor(x,model)
    if code==20:
        u,_=original(k,z,i,r,t)
        legacy,models=e.models14
        a,b=actor(u,models[0]),actor(u,models[1])
        prior=(a+b)*.5
        if legacy in (10,12):
            prior=b if (r.held>=17 or r.pause>=42 or r.n>=50 and r.items<r.n*.09) else .65*a+.35*b
        score=.5*prior+.5*score
    v=bias+score
    if r.repeat>=2 and not(z[i+2]==5 and 0<min(z[4])<20 and r.freeze<(23 if code>=31 else 24)):
        if v.argmax()==r.last:v[r.last]-=min(12.,2.2*r.repeat) if code>=31 else min(11,1.9*r.repeat)
    return int(v.argmax())

def follow(e,obs,old):
    if not hasattr(e,'adapt'):e.adapt=Match()
    r=e.adapt
    z=encode(e.k,obs)
    r.update(e.k,z,e.role)
    a=decide(e,r,z,obs['step'],*e.opt15)
    if a is None:
        if r.mode:
            e.response.reset_motion()
            e.exchange.clear()
            if hasattr(e,'match14'):del e.match14
            r.mode=False
        return r.sent(old(e,obs))
    r.decisions+=1
    r.mode=True
    return r.sent(a)

