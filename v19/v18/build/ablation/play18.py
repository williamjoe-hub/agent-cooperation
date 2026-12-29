"""Arbitrate a workstation change from the observed progress of both cooks."""
import numpy as np
import play17
from dynamics import encode
from tasks18 import weights,Journal,features,infer,walk,choose as commit
from work13 import area
from transfer8 import eligible

def load(path):
    table={}
    with np.load(path,allow_pickle=False) as data:
        for tag in data.files:
            if not tag.startswith('mode'):continue
            n=tag[4:]
            mode=int(data[tag])
            key=data['key'+n]
            key=int(key) if key.ndim==0 else tuple(map(tuple,key))
            unpack=weights
            table[key]=(mode,tuple(unpack(data[s]) for s in ('net'+n+'_0','net'+n+'_1') if s in data))
    return table

def select(e,obs,table):
    board=tuple(map(tuple,obs['objects']))
    if board in table:return table[board]
    if e.response.unseen and eligible(e.k):return table.get(area(e.k))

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
        score[b<-90]=-np.inf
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

def choose(e,obs,old):
    m,nets=e.config18
    if not hasattr(e,'journal18'):e.journal18=Journal()
    k,i=e.k,e.role
    r=e.journal18
    z=encode(k,obs)
    t=obs['step']
    r.update(k,z,i)
    if m in (61,62) and e.config17 and e.config17[0]==42:
        a=play17.act(e,obs,type(e).v16act)
    else:a=old(e,obs)
    if r.n<12 or r.error()<.165:
        r.life=0
        return r.sent(a)
    if m in (61,62,16):
        b=noisy(r,k,z,i,t,nets,14 if m==61 else 16,a)
        if m==61:r.life=min(5,r.life)
    elif m in (72,76,80):
        # Let a full supply route run only after the kitchen stops making progress.
        if m==76:
            stalled=r.pause18>=80 or r.flat>=24 or r.overdue>=25 or r.freeze>=21 or r.repeat>=4 or r.since16>=64
        else:stalled=r.flat>=16 or r.overdue>=16 or r.freeze>=15 or r.stall>=5 or r.held>=20 or r.since16>=42
        if stalled:r.flags=34 if m==76 else 24
        r.flags=max(0,getattr(r,'flags',0)-1)
        if not r.flags and not r.life:return r.sent(a)
        if z[i+2]==9 and r.stall<4 and r.repeat<=3:
            r.life=0
            return r.sent(a)
        b=commit(r,k,z,i,t,nets,5,a)
        if m==80:r.life=min(3,r.life)
    else:
        if t>=380 or r.freeze>=26 or r.repeat>=5 or r.stall>=7:
            r.life=0
            return r.sent(a)
        b=commit(r,k,z,i,t,nets,m,a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)
