"""Discounted hidden teammate profile inference from visible state transitions."""
from functools import lru_cache
import robust,responder
from dynamics import step
from robust import intent,COORDINATED,STATIC
from core import Controller,PROFILES
base=robust.Robust.observe
narrow_base=responder.narrow_route
MODES=tuple(range(COORDINATED,COORDINATED+len(PROFILES)))
@lru_cache(65536)
def hypotheses(k,old,j):
    return tuple(intent(k,old,j,m) for m in MODES)

def errors(actor,z,old):
    k=actor.k;i=actor.i;j=1-i
    observe={}
    for b in hypotheses(k,old,j):
        if b not in observe:
            u,_=step(k,old,*((b,actor.last) if i else (actor.last,b)))
            observe[b]=int(u[j]!=z[j] or u[j+2]!=z[j+2])
    return [observe[b] for b in hypotheses(k,old,j)]

def assess(actor,z,variant):
    old=actor.prev
    base(actor,z)
    actor.applied=False
    if old is None:
        actor.disc=[0.]*len(MODES)
        actor.n_eff=0.
        return
    actor.n_eff=0.992*actor.n_eff+1
    actor.disc=[s*.992+e for s,e in zip(actor.disc,errors(actor,z,old))]
    if actor.n_eff<12 or actor.moves<actor.n*.12:return
    best=min(range(len(actor.disc)),key=actor.disc.__getitem__)
    rate=actor.disc[best]/actor.n_eff
    if rate<.26 and rate+1.4/actor.n_eff<actor.error:
        actor.applied=True
        actor.mode=MODES[best]
        actor.error=rate

def install(mode):
    robust.Robust.observe=base
    responder.narrow_route=narrow_base
    if mode=='base':return
    if mode=='profiles':
        robust.Robust.observe=lambda self,z:assess(self,z,mode)
        return
    raise KeyError(mode)

original_intent=intent
def decorrelate(k,z,i,style):
    if style<100:return original_intent(k,z,i,style)
    combo=style-100
    idx={1:0,3:1,5:2,9:3}[z[i+2]]
    return original_intent(k,z,i,(combo>>(4*idx))&15)

EMBED=(0,1,2,3,4,5,8,9,10,11,12,13)
@lru_cache(49152)
def prepare(k,old,j):
    return [original_intent(k,old,j,t) for t in EMBED]
def update(actor,z,mode):
    old=actor.prev
    base(actor,z)
    k=actor.k;i=actor.i;j=1-i
    actor.applied=False
    if k.bridge: return
    if old is None:
        actor.global_loss=[0.]*12
        actor.loss_by_task={h:[0.]*12 for h in (1,3,5,9)}
        actor.mass=0
        actor.task_mass={h:0 for h in (1,3,5,9)}
        return
    a=prepare(k,old,j)
    costs={}
    for b in set(a):
        u,_=step(k,old,*((b,actor.last) if i else (actor.last,b)))
        costs[b]=int(u[j]!=z[j] or u[j+2]!=z[j+2])
    old_task=old[j+2]
    actor.mass=.990*actor.mass+1
    actor.task_mass[old_task]=.976*actor.task_mass[old_task]+1
    actor.global_loss=[.990*v+costs[b] for v,b in zip(actor.global_loss,a)]
    actor.loss_by_task[old_task]=[.976*v+costs[b] for v,b in zip(actor.loss_by_task[old_task],a)]
    if actor.mass<13 or actor.moves<actor.n*.12:return
    if mode=='bank':
        # fixed profile when prediction works across inventory groups
        pick=min(range(6,12),key=actor.global_loss.__getitem__)
        rate=actor.global_loss[pick]/actor.mass
        if rate<.23 and rate+.8/actor.mass<actor.error:
            actor.mode=EMBED[pick]
            actor.error=rate
            actor.applied=True
        return
    best=[]
    for h,v in actor.loss_by_task.items():
        scores=[s+9*g/actor.mass for s,g in zip(v,actor.global_loss)]
        best.append(min(range(12),key=scores.__getitem__))
    estimate=sum(actor.loss_by_task[h][t] for h,t in zip((1,3,5,9),best))/sum(actor.task_mass.values())
    global_rate=min(actor.global_loss)/actor.mass
    rate=.74*global_rate+.26*estimate
    if rate<.285 and rate+.9/actor.mass<actor.error:
        actor.mode=100+sum(EMBED[t]<<(4*q) for q,t in enumerate(best))
        actor.error=rate
        actor.applied=True

orig_install=install
def install(mode):
    robust.intent=original_intent
    if mode in ('mix','bank'):
        responder.narrow_route=narrow_base
        robust.Robust.observe=lambda self,z:update(self,z,mode)
        if mode=='mix':robust.intent=decorrelate
    else:orig_install(mode)
pre_install=install
def install(mode):
    if mode in ('one','source','dest'):
        from relay7 import route
        pre_install('base')
        def adapt(actor,z,remaining):
            a=route(actor,z,remaining,mode)
            actor.generic.applied=a is not None
            return narrow_base(actor,z,remaining) if a is None else a
        responder.narrow_route=adapt
    else:pre_install(mode)
old_install=install
def install(mode):
    if mode=='latent':
        from latent7 import refine
        old_install('base')
        def apply(self,z):
            old=self.prev
            base(self,z)
            refine(self,z,old,original_intent)
            self.applied=self.mode>=100
        robust.Robust.observe=apply
        robust.intent=decorrelate
    else:old_install(mode)
