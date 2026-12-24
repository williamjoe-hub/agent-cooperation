from service8 import anticipate,propose
from dynamics import step
from robust import _view
from core import Controller
def act(actor,z,remaining,kind):
    i=actor.i;j=1-i;k=actor.k
    if actor.acc<9:return None
    if not hasattr(actor,'sum9'):
        actor.sum9=[0.]*6
        actor.num9=0;actor.x9=None;actor.visits9=0
        actor.target9=actor.service_model
        actor.profiles=[Controller(r,True,True,0) for r in range(6)]
        for c in actor.profiles:c.k=k
    if actor.x9 is not None:
        for r in range(6):
            b=anticipate(k,actor.x9,j,r)
            u,_=step(k,actor.x9,*((b,actor.last) if i else (actor.last,b)))
            actor.sum9[r]=.991*actor.sum9[r]+int(u[j]!=z[j] or u[2+j]!=z[2+j])
        actor.num9=.991*actor.num9+1
    actor.x9=z
    if actor.num9<=6:return None
    score=min(actor.scores)/actor.acc
    if score<.16:return None
    best=min(range(6),key=actor.sum9.__getitem__)
    if kind in (30,31,32,33):
        if kind==31 and min(actor.sum9)/actor.num9>.255:return None
        if kind==32 and score<.315:return None
        actor.service_model=best if kind!=33 else 3
        action=propose(actor,z,remaining)
        actor.service_model=actor.target9
    else:
        if kind==35 and min(actor.sum9)/actor.num9>.29:return None
        action=actor.profiles[best if kind!=36 else 3].act(_view(k,z,400-remaining),i)
    if action is not None:actor.visits9+=1
    return action
