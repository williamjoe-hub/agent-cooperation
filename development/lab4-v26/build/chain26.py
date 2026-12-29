"""Preserve working ingredient handoffs. Replace a failing routine on the basis of measures in this episode."""
from stage26 import Arrival,bank,update,choose,load,entry,override,relay,REVIEW,tune
from catch26 import repair
from pathlib import Path
def better(w,a,t,p,m,v):
    rule,bc,warm,_,_=map(float,p)
    bad=min(w.bad)
    if w.strong(6)or bad<max(3,.15*t):return
    stuck=(w.still>=14 or w.dry>=27 or w.nochange>=24)
    if m==2:
        if a.side and (warm>(.55 if v<3 else .74) or w.dry>=16 and warm>.23):
            return ('dust2240',1)if v!=4 else ('dust1960',0)
        if not a.side and (warm>.81 and t>=15 and bad>=max(3,.19*t)or w.dry>=25 and warm>.55):
            return 'dust2520',0
        return
    if a.side:
        if warm>(.81 if v in (2,4)else .65)or warm>.43 and stuck:
            return ('plank2800',1)if v!=4 else ('plank1400',0)
    else:
        slow=stuck and w.dry>=18
        poor= w.stats[1][9]>3 and w.dry>=16
        if (v==2 and warm>.94 and t>=21 and bad>=max(4,.19*t))or (v==3 and warm>.8 and t>=29 and bad>=.22*t) or ((slow or poor) and warm>.28):
            return 'plank2240',0
def choose26(e,o,old,weights,rail,v):
    m=e.surface24;w,z=entry(e,o);i=e.role;t=o['step']
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    ready=getattr(a,'refined',False)
    if not ready and t<=249:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if not ready and (t in REVIEW or m==8 and 25<=t<=249 and w.dry==26):
            p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
            option=better(w,a,t,p,m,v)
            if option:
                a.policy,a.shake=option;a.first=t;a.refined=True;a.pick=-1
                e.debug26={'t':t,'p':list(map(float,p))}
        if getattr(a,'refined',False):
            if m==8 and t-a.first>31 and w.dry>=29 and w.nochange>=14 and not hasattr(a,'retry'):
                a.retry=True;a.policy='span1920';a.shake=1;a.pick=-1
            x=choose(a,z,t,load(weights(a.policy)),a.shake)
            y=w.sent(e,override(e,x),3 if m==2 else 4)
        else:y=relay(e,m,z,t,a,w,weights,rail,1)
        if y is not None:return repair(e,o,tune(e,o,y,2))
    a.pick=-1
    return repair(e,o,tune(e,o,w.sent(e,old(e,o),0),2))
def trial(e,o,old,version,more):
    root=e.root24
    if e.surface24 not in (2,8):return old(e,o)
    def weights(name):
        if name.startswith(('dust','plank')):
            tag=name.rstrip('0123456789')
            return Path(__file__).parent/'act'/tag/('net'+name[len(tag):]+'.npz')
        return root/('fit25_'+name+'.npz')
    return choose26(e,o,type(e).prior25,weights,lambda m:root/('rail25_'+str(m)+'.npz'),version)
