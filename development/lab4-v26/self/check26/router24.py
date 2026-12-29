"""Per-match regime controller. Only immutable board indexes and fitted policies are shared."""
from functools import lru_cache
import numpy as np
from dynamics import encode
import sense24, identify24, decide24, pilot24
import cooks25, tureen24, brigade24, guide24, turn24, roam24
import specialist24, lane24, stove24, circuit24, ferry24, lastcall24, flight24

@lru_cache(2)
def layout(path):
    with np.load(path,allow_pickle=False)as f:
        return {tuple(map(tuple,f[key].tolist())):int(key[1:]) for key in f.files if key.startswith("m")}

@lru_cache(4)
def tables(path,m):
    with np.load(path,allow_pickle=False)as f:
        result={}
        for tag in f.files:
            if not tag.startswith('k%d_'%m):continue
            g=int(tag.split('_')[1])
            result[g]=(f[tag],f['a'+tag[1:]],int(f['g'+tag[1:]]))
        return result

def control(e,obs,old):
    m=e.surface24
    if m is None or m==8:
        if not e.active and ferry24.eligible(e.k):
            return ferry24.choose(e,obs,old)
        if not e.active and e.response.unseen and not e.k.bridge:
            return roam24.choose(e,obs,lambda agent,o:lastcall24.choose(agent,o,old))
        return old(e,obs)
    root=e.root24
    if m==2:
        return old(e,obs) if e.active else circuit24.choose(e,obs,old)
    bank=sense24.load(root/'sense24.npz')
    if m==3:
        if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
        s=e.sense24
        s.update(e.k,encode(e.k,obs),e.role)
        return s.sent(old(e,obs) if e.active else stove24.choose(e,obs,old))
    if m in (4,6) and not e.active and hasattr(e,'books24'):
        s=e.sense24
        x=min(s.loss);t=e.track24.t;prob=sum(s.prob[:3])
        if getattr(e,'bias24',False):
            gate=x<=.129*t+1.0 and (t<38 or x<=.067*t+.3 or prob>=.26)
        else:
            gate=t>=11 and x<=.10*t and (prob>=.65 or x<=.045*t)
        e.bias24=gate
        if gate:
            g=16
            if m==4:
                delta=s.lp[1]-max(s.lp[0],s.lp[2])
                if delta>1.65:e.supplyMode24=15
                if delta<-.65:e.supplyMode24=16
                g=getattr(e,'supplyMode24',16)
            a=decide24.decision(e,encode(e.k,obs),6,e.expert24[g],obs['remaining'])
            if a is not None and s.frozen<6:
                s,r=decide24.observe(e,obs,bank)
                return s.sent(decide24.commit(e,a))
    s,r=decide24.observe(e,obs,bank)
    if e.active:return s.sent(old(e,obs))
    if not hasattr(e,'books24'):
        e.books24=tables(root/'response24.npz',m)
        e.expert24={g:{6:v}for g,v in e.books24.items() if g>=10}
        e.model24=identify24.read(root/'identify24.npz')
        e.profile24=identify24.read(root/'profile24.npz')
    if m==9:
        if not hasattr(e,'record24'):e.record24=specialist24.Record()
        w=e.record24;w.observe(e,m)
        gate=r.t>=21 and not w.fed and not w.held and w.stat.features()[5]>.13 and min(s.loss)>.15*r.t and 10 in e.expert24
        import rotor25
        move=rotor25.action(e,obs,gate,brigade24.action(e,obs,gate))
        if move is not None:return s.sent(decide24.commit(e,move))
        if gate:
            return s.sent(pilot24.react(e,obs,old,e.expert24[10],6,m))
        return s.sent(tureen24.choose(e,obs,lane24.choose(e,obs,old,lane24.load(root/'novel.npz'),s.prob)))
    if m in (4,6) and r.t>=9 and min(s.loss)<=.081*r.t and sum(s.prob[:3])>.74:
        g=16 if m==6 else 15 if s.lp[1]>max(s.lp[0],s.lp[2])+.5 else 16
        a=decide24.decision(e,s.previous,6,e.expert24[g],obs['remaining'])
        if a is not None and s.frozen<4 and s.clash<4:
            return s.sent(decide24.commit(e,a))
    if m in (1,4,6):
        def prior():
            if m==4:return specialist24.act(e,obs,old,m)
            return guide24.act(e,obs,old,m,specialist24,int(m==1))
        return s.sent(cooks25.invoke(e,obs,m,prior,root/'cooks25.npz'))
    if m==0:
        return s.sent(guide24.act(e,obs,old,m,specialist24,0))
    if m==7:
        return s.sent(turn24.play(e,obs,lambda:specialist24.act(e,obs,old,m)))
    return s.sent(specialist24.act(e,obs,old,m))


