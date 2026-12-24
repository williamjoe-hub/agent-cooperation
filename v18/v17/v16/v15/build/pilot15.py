"""Estimate regularity online and choose a response for this episode."""
from switch14 import Match,actor
from chef15 import features,weights
from dynamics import encode
import numpy as np

def follow(e,obs,code,nets,old):
    if not hasattr(e,'adapt'):e.adapt=Match()
    r=e.adapt
    i,k=e.role,e.k
    t=obs['step']
    z=encode(k,obs)
    r.update(k,z,i)
    a=choose(r,z,k,i,t,code,nets,e.models14)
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

def choose(r,z,k,i,t,code,nets,oldnets):
    if r.n<12 or t>=379:return
    if r.idle>=12 or hasattr(r,"excursion"):
        from release15 import blocked
        move=blocked(r,z,k,i)
        if move is not None:return move
    if code==30:return
    if code in (40,41,42,43):
        if r.n>=18 and (r.held>=19 or r.pause>=43 or r.quiet>=38 or r.freeze>=26):
            r.recovery=t+65
        if code in (40,41) and (getattr(r,'recovery',0)<t):return
        if code in (42,43) and r.error()<.317:return
        code=20 if code in (40,42) else 11
    err=r.error()
    if code>=10 and err<.16:return
    if code<10 and err>=.16:return
    if code>=20 and err<.212:return
    if code in (31,32,33,34):
        r.cold=getattr(r,'cold',0)+1 if min(z[4])==0 else 0
        if not hasattr(r,'until'):r.until=0
        if t>r.until+8:
            jam=r.stall>=5 or r.repeat>=3 or r.freeze>=19 or r.quiet>=31
            food=r.cold>=17 and z[3-i]!=5 and z[2+i] in (1,3)
            if code==31 and jam or code==32 and food or code==33 and (food or jam) or code==34 and (jam or r.held>=22 and r.pause>=42):
                r.until=t+(24 if code==32 else 18)
        if t>=r.until:return
        x,b=features(k,z,i,r,t)
        v=b+actor(x,nets[1])
        if r.repeat>=2 and v.argmax()==r.last and not(z[i+2]==5 and 0<min(z[4])<20 and r.freeze<23):
            v[r.last]-=min(12.,2.2*r.repeat)
        return int(v.argmax())
    if r.amber:
        r.amber-=1
        return
    if r.freeze>=32 or r.quiet>=40:
        if r.mode:r.amber=15
        return
    if code==1:net=nets[0]
    elif code==10:net=nets[1]
    elif code==11:net=nets[2]
    elif code==12:net=nets[2 if err>.35 or r.pause>=35 or r.held>=17 else 1]
    elif code==13:net=None
    elif code==14:
        if err<.29:return
        net=nets[2]
    elif code==15:
        if err>=.34:return
        net=nets[1]
    else:net=nets[0]
    x,b=features(k,z,i,r,t)
    v=b+actor(x,net)if net is not None else b+.5*actor(x,nets[1])+.5*actor(x,nets[2])
    if 20<=code<30:
        from chef14 import features as prev
        u,g=prev(k,z,i,r,t)
        legacy,models=oldnets
        a,b=actor(u,models[0]),actor(u,models[1])
        old=(a+b)*.5
        if legacy in (10,12):
            old=b if (r.held>=17 or r.pause>=42 or r.n>=50 and r.items<r.n*.09) else .65*a+.35*b
        w=actor(x,nets[2])
        v=features(k,z,i,r,t)[1]
        if code==20:v+=.5*old+.5*w
        if code==21:v+=.34*old+.33*w+.33*actor(x,nets[1])
        if code==22:v+=.25*old+.75*actor(x,nets[1])
        if code==23:v+=.30*old+.20*w+.50*actor(x,nets[0])
        if code==24:v+=.25*old+.25*w+.50*actor(x,nets[1])
        if code==25:v+=.6*actor(x,nets[1])+.4*w
        if code==26:v+=.6*old+.4*actor(x,nets[1])
        if code==27:v+=.4*old+.6*w if r.held>=15 or r.pause>=32 else .60*old+.4*actor(x,nets[1])
    if r.repeat>=2 and not(z[i+2]==5 and 0<min(z[4])<20 and r.freeze<24):
        if v.argmax()==r.last:v[r.last]-=min(11,1.9*r.repeat)
    return int(v.argmax())


