"""Keep the incumbent convention until the other player demonstrates a different routine."""
from public25 import Arrival,bank,entry,update,override,choose,load,relay,assign,select,final
from winch26 import tune

REVIEW=(11,15,21,29,38,52,67,82,102,126,151,183,220)
OLD=(12,18,26,38,56,72,88,108,136)
def agree(prob,w,t,level):
    rule,bc,warm,pg,cold=prob
    if w.strong(6) or min(w.bad)<max(2,t*.09):return False
    stall=w.dry>=25 or w.pause>=8 or w.still>=12 or w.nochange>=27
    if level==0:return pg>(.81 if t<21 else .65)
    if level==1:return t>=21 and pg>.83
    if level==2:return pg>.58 or stall and pg>.22 and warm<.30 and rule+bc<.23
    return False
def pastry(e,m,z,t,a,w,weights,rail,version):
    # The two sides of the short pass use different timing and stirring policies.
    if version in (3,4) and m==2 and not getattr(a,'refined',False):
        if t in (12,18,24,32,51,74,111,153,205,258)or (t>14 and w.dry==29):
            if min(w.bad)>=max(2,.134*t)and not w.strong(5):
                p=a.guess.vote(e.k,z,e.role,t,m,bank(weights('arrival10')))
                if p[2]>.50 or sum(p[2:])>.77 or w.dry>=26 and p[0]<.09:
                    a.policy='amber1800'if a.side else 'amber1440'
                    a.refined=True;a.first=t;a.pick=-1
    if m==2 and getattr(a,'refined',False):
        x=choose(a,z,t,load(weights(a.policy)),0)
        return w.sent(e,override(e,x),3)
    def choose_model(name):
        if m==2 and version in (0,1,2,4) and name.startswith('birch'):
            return weights('amber1800'if a.side else 'amber1440')
        return weights(name)
    return relay(e,m,z,t,a,w,choose_model,rail,1)
def control(e,o,old,weights,rail,version):
    m=e.surface24;i=e.role
    w,z=entry(e,o);t=o['step']
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    schedule={0:('dill1800',1,2),4:('roller1680',1,2),5:('desert1560',1,0),7:('door1680',0,2)}
    if version==1:schedule[1]=('glint1800',0,1)
    if version==2:
        schedule={0:('dill1800',1,0),4:('roller1680',1,0),5:('desert1560',1,1),7:('door1680',1,1)}
    watching=m in schedule or m==2 and version in (3,4)
    if t<=(258 if watching else 136) and not getattr(a,'refined',False) and (watching or not getattr(a,'policy',None)):
        a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if m in (2,8):
            x=pastry(e,m,z,t,a,w,weights,rail,version)
            if x is not None:return tune(e,o,x,2)
        else:
            if m in schedule and not getattr(a,'refined',False)and t in REVIEW:
                pref,sh,level=schedule[m]
                p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                if agree(p,w,t,level):
                    a.policy=pref;a.first=t;a.shake=sh;a.refined=True;a.pick=-1
                    e.debug26={'t':t,'p':[float(x)for x in p]}
            if not getattr(a,'policy',None) and (t in OLD or t<136 and (w.pause==11 or w.dry==32)):
                if t>=10:
                    s=a.guess;p=s.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                    key=assign(m,t,p,w,s,a,z,i,1)
                    if key:a.policy,a.shake=key;a.first=t
            if getattr(a,'policy',None):
                x=choose(a,z,t,load(weights(a.policy)),a.shake)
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
    if e.surface24 in (None,9):return old(e,o)
    root=e.root24
    def path(name):
        for tag in ('dill','glint','desert','roller','door','amber','granary'):
            if name.startswith(tag):return Path(__file__).parent/'act'/tag/('net'+name[len(tag):]+'.npz')
        return root/('fit25_'+name+'.npz')
    return control(e,o,type(e).prior25,path,lambda m:root/('rail25_'+str(m)+'.npz'),version)
