"""Two-sided exchange. Select independent ingredient and serving responses, with continuity of current-round motion history."""
from stage26 import REVIEW,condition,Arrival,bank,update,tune,choose,load,entry,override,relay
def select26(a,w,p,t,m,v):
    rule,bc,warm,pg,cold=map(float,p)
    bad=min(w.bad)
    if w.strong(6)or bad<max(3,.15*t):return
    side=a.side
    if m==2:
        if side:
            if v==1:return 'dust1960',0
            if v==2 and (warm>.55 or w.dry>=16 and warm>.23):return 'dust2240',1
            if v==3 and (warm>.71 and bad>=max(3,.17*t)or w.dry>=26 and warm>.24):return 'dust1960',0
            if v==4 and (warm>.57 or (bad>=.25*t and t>=29 and w.dry>=14)):return 'dust1960',0
        elif (warm>.81 and t>=15 and bad>=max(3,.19*t))or (w.dry>=25 and warm>.55):
            return 'dust2520',0
    elif m==8:
        if side:
            if v==1 or (v==2 and warm>.65)or (v==3 and warm>.80)or(v==4 and (warm>.94 or w.dry>=30 and warm>.52)):
                return 'plank2800',1
        elif (v==1 or v==2 and warm>.65 or v==3 and warm>.81 or warm>.92 and t>=21 and bad>=max(4,.19*t))or (w.dry>=24 or w.nochange>=22 or w.still>=12 or w.pause>=8)and warm>.58:
            return 'plank2240',0
def choice(e,o,old,weights,rail,v):
    w,z=entry(e,o);t=o['step'];i=e.role;m=e.surface24
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    if not hasattr(a,'refined') and t<=220:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if not hasattr(a,'refined') and t in REVIEW:
            p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
            key=select26(a,w,p,t,m,v)
            if key:
                a.policy,a.shake=key;a.first=t;a.refined=True;a.pick=-1
                e.debug26={'t':t,'p':list(map(float,p)),'bad':int(min(w.bad))}
        if hasattr(a,'refined'):
            x=choose(a,z,t,load(weights(a.policy)),a.shake)
            y=w.sent(e,override(e,x),3 if m==2 else 4)
            return tune(e,o,y,2)
        x=relay(e,m,z,t,a,w,weights,rail,1)
        if x is not None:return tune(e,o,x,2)
    a.pick=-1
    return tune(e,o,w.sent(e,old(e,o),0),2)
def trial(e,o,old,version,more):
    from pathlib import Path
    root=e.root24
    if e.surface24 not in (2,8):return old(e,o)
    def weights(name):
        if name.startswith(('dust','plank')):
            tag=name.rstrip('0123456789')
            return Path(__file__).parent/'act'/tag/('net'+name[len(tag):]+'.npz')
        return root/('fit25_'+name+'.npz')
    return choice(e,o,type(e).prior25,weights,lambda m:root/('rail25_'+str(m)+'.npz'),version)

