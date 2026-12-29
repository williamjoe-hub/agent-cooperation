"""Visible-trajectory adaptation on the public layouts."""
from public25 import Arrival,bank,entry,update,override,choose,load,relay,assign,select,final
from winch26 import tune
from catch26 import repair
from vigil26 import Vigil
from rail25 import fetch
REVIEW=(11,15,21,29,38,52,67,82,102,126,151,183,220)
OLD=(12,18,26,38,56,72,88,108,136)

def assisted(e,w,z,action,rails,version):
    m=e.surface24;i=e.role
    if e.active or w.blocked>=4 or w.pause>5 or not w.strong(6):return action
    if m==3 and z[i]//4%e.k.w<e.k.w//2:tag=('xright','xleft')[i]
    elif m==1:tag='turnstile'
    elif m==8 and z[i] in e.k.feed:tag=('silo','silo1')[i]
    else:return action
    u=fetch(e.k,z,i,rails(tag),0)
    if u is None or u==action or w.pause>2 and w.last==u and u!=4:return action
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    e.score25.pick=-1
    return w.sent(e,override(e,u),8)

def serving(a,w,p,t,m,v):
    rule,bc,warm,pg,cold=map(float,p)
    bad=min(w.bad)
    if w.strong(6)or bad<max(3,.15*t):return
    if m==2:
        if a.side and (warm>.55 or w.dry>=16 and warm>.23):return 'dust2240',1
        if not a.side and (warm>.81 and t>=15 and bad>=max(3,.19*t) or w.dry>=25 and warm>.55):
            return 'dust2520',0
    else:
        stuck=w.still>=14 or w.dry>=27 or w.nochange>=24
        if a.side:
            if warm>.81 or warm>.43 and stuck:return 'ladle1920',1
        elif ((warm>.94 and t>=21 and bad>=max(4,.19*t))or ((stuck and w.dry>=18 or w.stats[1][9]>3 and w.dry>=16) and warm>.28)):
            if stuck or t>=50 and w.dry>=18:return 'ladle1920',0

from waves26 import Coast
LOOKUP={1:('saucer2000',1),3:('tart1600',0),4:('spinner2000',1),5:('fountain1600',1),6:('clover2000',1),7:('arcade1600',1)}
GROVE={1:('saucer400',1),3:('tart800',0),5:('fountain1200',1),6:('clover800',1),7:('millpond1200',1)}

def forecast(m,a,w,p,t,v,stall):
    table=GROVE if v in (2,4) else LOOKUP
    if m not in table or t<15 or min(w.bad)<max(3,.14*t) or w.strong(7):return
    rule,bc,warm,pg,cold=map(float,p)
    if pg>.205 or rule>.23 or cold>.32:return
    if warm+bc<.60 and not (warm>.38 and stall):return
    other,student,trained=a.reader.posterior(a.k,w.old,a.i,t,w,a.weights('coast'))
    if v in (1,2):
        if trained>.72 and (warm>.3 or t>=21):return table[m]
    if v in (3,4):
        if t<=82 and (trained>.87 or trained>.46 and warm>.64) and student<.45:return table[m]
    if v==5:
        if trained>.45 and t>=21 and bc<.43 and warm>.49:return table[m]
    if v==6:
        if (warm>.68 or t>=29 and warm>.5 and cold<.10):return table[m]

def expert(m,a,w,p,t,v):
    rule,bc,warm,pg,cold=map(float,p)
    last=getattr(a,'current',0.)
    a.current=pg
    a.conf=getattr(a,'conf',0.)+pg
    a.votes=getattr(a,'votes',0)+1
    mean=a.conf/a.votes
    stall=w.dry>=24 or w.pause>=8 or w.nochange>=22 or w.still>=12
    bad=min(w.bad)
    if w.strong(6)or bad<max(2,.09*t):return
    hint=forecast(m,a,w,p,t,v,stall)
    if hint:return hint
    if m==0 and warm+pg+cold>.82:return 'okra2700',0
    if m==7 and pg>(.81 if t<21 else .65):return 'harvest2850',0
    if bad<max(3,.15*t):return
    if m==1 and pg>.88 and mean>.60 and t>=21:return 'glint1800',0
    if m==3 and warm>.79 and t>=15 and bad>=max(3,.18*t)and not w.strong(7):return 'custard2640',0
    if m==4 and (pg>.9 and mean>.58 and t>=21 or stall and pg>.62 and mean>.31):return 'roller1680',1
    if m==5:
        if pg>.81 and last>.68 and t>=21:return 'desert1560',1

def control(e,o,prior,weights,rail,rails,v=1):
    m=e.surface24;i=e.role;t=o['step']
    w,z=entry(e,o)
    a=update(e,w,z,t)
    if m in LOOKUP:
        if not hasattr(a,'pilot'):
            from look26 import Partner
            a.pilot=Partner(e.k,z,i)
        elif t:a.pilot.note(z,w.last,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    if m in (0,7):
        if not hasattr(a,'motor'):a.motor=Vigil(e.k,z,i)
        if t:a.motor.note(z,w.last,t)
    if not getattr(a,'refined',False) and t<=(249 if m==8 else 220):
        if m in LOOKUP:
            if not hasattr(a,'reader'):
                a.reader=Coast()
                a.guess=a.reader.a
                a.weights=weights
            a.reader.watch(e.k,z,i,t,w,weights('moves'))
        else:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if not getattr(a,'refined',False) and (t in REVIEW or m==8 and 25<=t<=249 and w.dry==26):
            p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
            key=serving(a,w,p,t,m,v)if m in (2,8)else expert(m,a,w,p,t,v)
            if key:
                a.policy,a.shake=key;a.first=t;a.refined=True;a.pick=-1
        if m in (2,8):
            if getattr(a,'refined',False):
                x=choose(a,z,t,load(weights(a.policy)),a.shake)
                y=w.sent(e,override(e,x),3 if m==2 else 4)
            else:y=relay(e,m,z,t,a,w,weights,rail,1)
            if y is not None:return assisted(e,w,z,repair(e,o,y if m==8 and getattr(a,"refined",False)else tune(e,o,y,2)),rails,v)
        else:
            if not getattr(a,'policy',None) and (t in OLD or t<136 and (w.pause==11 or w.dry==32)):
                if t>=10:
                    s=a.guess;p=s.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                    key=assign(m,t,p,w,s,a,z,i,1)
                    if key:a.policy,a.shake=key;a.first=t
            if getattr(a,'policy',None):
                p=load(weights(a.policy))
                if len(p[0])==576:
                    x=choose(a.pilot,z,t,p,a.shake)
                elif getattr(a,'refined',False)and hasattr(a,'motor'):x=a.motor.take(z,t,p)
                else:x=choose(a,z,t,p,a.shake)
                return assisted(e,w,z,w.sent(e,override(e,x),5),rails,v)
            if m==7 and w.strong(7):
                u=select(e,w,z,1,rail(m))
                if u is not None:return w.sent(e,override(e,u),1)
    a.pick=-1
    x=prior(e,o)
    if m in (0,4):return final(e,w,z,x,2 if m==0 else 1)
    if m in (2,8):x=repair(e,o,tune(e,o,w.sent(e,x,0),2))
    else:x=w.sent(e,x,0)
    return assisted(e,w,z,x,rails,v) if m in (1,3,8) else x

def trial(e,o,old,version,more):
    from pathlib import Path
    from functools import lru_cache
    if e.surface24 in (None,9):return old(e,o)
    if not hasattr(e,'test26'):
        import sys
        sys.path.insert(0,str(Path(__file__).parents[1]/'rooms/release/agent'))
        e.test26=True
    root=e.root24
    @lru_cache(24)
    def path(name):
        if name=='coast':return Path(__file__).parent/'clues/coast64.npz'
        if name=='moves':return Path(__file__).parent/'clues/moves.npz'
        tag=name.rstrip('0123456789')
        p=Path(__file__).parent/'act'/tag/('net'+name[len(tag):]+'.npz')
        if p.exists():return p
        return root/('fit25_'+name+'.npz')
    if not hasattr(e,'map26'):e.map26=path
    m=e.surface24
    return control(e,o,type(e).prior25,e.map26,lambda m:root/('rail25_'+str(m)+'.npz'),lambda tag:Path(__file__).parent/'rail'/tag/f'm{m}.npz',version)

