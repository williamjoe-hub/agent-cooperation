"""Candidate classroom. Local experiments use the same observation path as deployment."""
from public25 import Arrival,bank,entry,update,override,choose,load,relay,assign,select,final
from winch26 import tune
from vigil26 import Vigil
REVIEW=(11,15,21,29,38,52,67,82,102,126,151,183,220)
OLD=(12,18,26,38,56,72,88,108,136)
def condition(a,p,w,t,mode):
    rule,bc,warm,pg,cold=map(float,p)
    count=getattr(a,'votes',0)
    last=getattr(a,'current',0.)
    a.current=pg
    a.conf=getattr(a,'conf',0.)+pg
    a.votes=count+1
    mean=a.conf/a.votes
    stall=w.dry>=24 or w.pause>=8 or w.nochange>=22 or w.still>=12
    bad=min(w.bad)
    if w.strong(6) or bad<max(2,.09*t):return False
    if mode==0:return pg>(.81 if t<21 else .65)
    if mode==4:return warm+pg+cold>.82
    if mode==30:return t>=15 and warm+pg+cold>.925 and bad>=max(3,.18*t)or stall and warm+pg+cold>.71
    if mode==31:return (t>=15 and warm+pg>.85 and bad>=max(3,.18*t))or stall and pg>.50
    if bad<max(3,.15*t):return False
    if mode==12:return pg>.88 and mean>.60 and t>=21
    if mode==13:return pg>.81 and last>.68 and t>=21
    if mode==14:return pg>.91 and mean>.77 and t>=21
    if mode==15:return pg>.9 and mean>.58 and t>=21 or stall and pg>.62 and mean>.31
    if mode==16:return pg>.86 and mean>.64 and t>=15 or stall and pg>.75
    if mode==18:return warm>.81 and t>=15 and bad>=max(3,.19*t)
    if mode==19:return warm>.65
    if mode==20:return warm>.92 and t>=21 and bad>=max(4,.19*t)or stall and warm>.58
    if mode==21:return t>=15 and bad>=max(3,.18*t)
    if mode==22:return t>=11
    if mode==23:return stall and warm>.4
    if mode==32:return pg>.92 and t>=15 and mean>.76 or stall and mean>.5 and pg>.67
    return False
def schedule(v):
    if v==1:return {0:('okra2700',0,4),1:('glint1800',0,12),4:('roller1680',1,15),5:('desert1560',1,13),7:('harvest2850',0,0)}
    if v==2:return {0:('okra2400',0,30),1:('glint1800',0,15),4:('roller1680',1,12),5:('desert1560',1,14),7:('harvest2850',0,16)}
    if v==3:return {0:('okra2700',0,31),1:('glint1800',0,16),4:('roller1680',1,14),5:('desert1560',1,32),7:('harvest2850',0,12)}
    return {}
def pastry(e,m,z,t,a,w,weights,rail,v):
    if m==2 and not getattr(a,'refined',False)and t in REVIEW:
        p=a.guess.vote(e.k,z,e.role,t,m,bank(weights('arrival10')))
        gate=([22,19,18][v-1] if a.side else [20,18,19][v-1])if v<=3 else 20
        if condition(a,p,w,t,gate):
            a.policy=('amber1680'if v==1 else 'amber1800' if v==2 else 'amber1440')if a.side else 'amber1440'
            a.first=t;a.pick=-1;a.refined=True
            e.debug26={'t':t,'p':list(map(float,p))}
    if m==2 and getattr(a,'refined',False):
        a0=choose(a,z,t,load(weights(a.policy)),int(a.side))
        return w.sent(e,override(e,a0),3)
    def prior(name):
        if m==2 and name.startswith('birch') and v!=1:return weights('amber1800'if a.side else 'amber1440')
        return weights(name)
    return relay(e,m,z,t,a,w,prior,rail,1)
def control(e,o,old,weights,rail,v):
    m=e.surface24;i=e.role;t=o['step']
    w,z=entry(e,o)
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    plans=schedule(v)
    option=plans.get(m)
    if option and option[0].startswith(('okra','harvest','keep','pale','lemon','outpost')):
        if not hasattr(a,'motor'):a.motor=Vigil(e.k,z,i)
        if t:a.motor.note(z,w.last,t)
    if not getattr(a,'refined',False) and t<=220:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if m in (2,8):
            x=pastry(e,m,z,t,a,w,weights,rail,v)
            if x is not None:return tune(e,o,x,2)
        else:
            if option and not getattr(a,'refined',False) and t in REVIEW:
                policy,shake,mode=option
                p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                if condition(a,p,w,t,mode):
                    a.policy=policy;a.first=t;a.shake=shake;a.refined=True;a.pick=-1
                    e.debug26={'t':t,'p':list(map(float,p))}
            if not getattr(a,'policy',None) and (t in OLD or t<136 and (w.pause==11 or w.dry==32)):
                if t>=10:
                    s=a.guess;p=s.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                    key=assign(m,t,p,w,s,a,z,i,1)
                    if key:a.policy,a.shake=key;a.first=t
            if getattr(a,'policy',None):
                p=load(weights(a.policy))
                if getattr(a,'refined',False)and hasattr(a,'motor'):x=a.motor.take(z,t,p)
                else:x=choose(a,z,t,p,a.shake)
                if getattr(a,'refined',False):e.hits26=getattr(e,'hits26',0)+1
                return w.sent(e,override(e,x),5)
            if m==7 and w.strong(7):
                u=select(e,w,z,1,rail(m))
                if u is not None:return w.sent(e,override(e,u),1)
    a.pick=-1
    x=old(e,o)
    if m in (0,4):return final(e,w,z,x,2 if m==0 else 1)
    if m in (2,8):return tune(e,o,w.sent(e,x,0),2)
    return w.sent(e,x,0)
def trial(e,o,old,version,more):
    from pathlib import Path
    root=e.root24
    if e.surface24 is None or e.surface24==9:return old(e,o)
    from functools import lru_cache
    @lru_cache(20)
    def weights(name):
        if name[-1].isdigit():
            stem=name.rstrip('0123456789')
            path=Path(__file__).parent/'act'/stem/('net'+name[len(stem):]+'.npz')
            if path.exists():return path
        return root/('fit25_'+name+'.npz')
    if not hasattr(e,"lookup26"):e.lookup26=weights
    return control(e,o,type(e).prior25,e.lookup26,lambda m:root/('rail25_'+str(m)+'.npz'),version)


