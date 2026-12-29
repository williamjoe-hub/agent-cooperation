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
    if e.response.unseen and eligible(e.k):
        k=e.k
        zone=area(k)
        if zone==3:
            # In an asymmetric room, a single station choice can impose an expensive
            # return trip after pickup. Preserve the previous controller there.
            p,q=k.pots
            a=k.link[k.onions[0],p]-k.link[k.onions[0],q]
            b=k.link[k.plates[0],p]-k.link[k.plates[0],q]
            if a*b<0 and max(abs(a),abs(b))>=6 and min(abs(a),abs(b))>=3:
                return None
        return table.get(zone)

def noisy(r,k,z,i,t,nets,old):
    if not r.life:
        x,b,f=features(k,z,i,r,t)
        s=z[i]
        v=infer(nets[0],x)
        if len(nets)>1:v=(v+infer(nets[1],x))*.5
        score=b+v
        if not hasattr(r,'rng'):r.rng=np.random.default_rng(11372+37*i+985*s)
        temp=.45
        score=score+r.rng.gumbel(size=len(b))*temp
        score[b<-90]=-np.inf
        for j in range(15):
            if b[j]<-90:continue
            a=walk(k,s,z[4],j,f[j])
            if a==old:score[j]+=3.
            if r.repeat>=2 or r.stall>=2:
                if a==r.last and not(z[i+2]==5 and 0<min(z[4])<=20 and r.freeze<18):
                    score[j]-=min(14,1.25*max(r.stall,r.repeat))
        r.job=int(score.argmax());r.cell=f[r.job];r.life=11 if r.job<10 else 1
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
    if m==61:
        # The previous route works well with a partner who follows short paths.
        # Wait until the observed decisions disagree persistently before switching.
        if r.n<12 or r.error()<.165:
            r.life=0
            return r.sent(old(e,obs))
        if r.error()>=.50 and (r.n>=23 or r.error()>=.585):r.accept=True
        if not getattr(r,'accept',False):return r.sent(old(e,obs))
    if m==61 and e.config17 and e.config17[0]==42:
        a=play17.act(e,obs,type(e).v16act)
    else:a=old(e,obs)
    if r.n<12 or r.error()<.165:
        r.life=0
        return r.sent(a)
    if m==61:
        b=noisy(r,k,z,i,t,nets,a)
        r.life=min(5,r.life)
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
