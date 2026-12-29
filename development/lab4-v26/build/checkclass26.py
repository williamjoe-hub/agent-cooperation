"""Test estimated benefit before selecting any additional expert."""
from stage26 import REVIEW,OLD,Arrival,bank,update,choose,load,entry,override,assign,select,final
from pathlib import Path
def match(a,w,t,p,v):
    if w.strong(7):return False
    rule,bc,warm,pg,raw=map(float,p)
    bad=min(w.bad)
    if v==1:return t>=15 and bc>.67 and bad>=max(2,t*.08)
    if v==2:return t>=11 and bc>.55 and bad>=max(2,t*.087)
    if v==3:return t>=15 and bc+warm>.74 and bad>=max(3,t*.134)
    if v==4:return t>=11 and bad>=max(2,t*.08)
    if v==5:return t>=15 and warm>.79 and bad>=max(3,t*.18)
    return False
def control(e,o,old,weights,rail,v,expert):
    m=e.surface24;i=e.role;t=o['step']
    w,z=entry(e,o)
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    if not hasattr(a,'refined') and t<=220:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if not hasattr(a,'refined')and t in REVIEW:
            p=a.guess.vote(e.k,z,i,t,m,bank(weights('arrival10')))
            if match(a,w,t,p,v%10):
                a.policy=expert;a.first=t;a.shake=int(v>=10);a.refined=True;a.pick=-1
                e.debug26={'t':t,'p':list(map(float,p))}
        if not getattr(a,'policy',None) and (t in OLD or t<136 and (w.pause==11 or w.dry==32)):
            if t>=10:
                s=a.guess;p=s.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                key=assign(m,t,p,w,s,a,z,i,1)
                if key:a.policy,a.shake=key;a.first=t
        if getattr(a,'policy',None):
            p=load(weights(a.policy))
            x=choose(a,z,t,p,a.shake)
            if hasattr(a,'refined'):e.hits26=getattr(e,'hits26',0)+1
            return w.sent(e,override(e,x),5)
        if m==7 and w.strong(7):
            u=select(e,w,z,1,rail(m))
            if u is not None:return w.sent(e,override(e,u),1)
    a.pick=-1
    x=old(e,o)
    if m in (0,4):return final(e,w,z,x,2 if m==0 else 1)
    return w.sent(e,x,0)
def trial(e,o,old,version,more):
    tag=more[0];tok=tag.rstrip('0123456789');root=e.root24
    def weights(name):
        if name==tag:return Path(__file__).parent/'act'/tok/('net'+str(tag[len(tok):])+'.npz')
        return root/('fit25_'+name+'.npz')
    return control(e,o,type(e).prior25,weights,lambda m:root/('rail25_'+str(m)+'.npz'),version,tag)
