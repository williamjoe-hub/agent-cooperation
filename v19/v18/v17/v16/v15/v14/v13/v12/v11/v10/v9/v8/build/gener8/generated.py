import responder, mixture, robust, core
from dynamics import step, decode
from robust import COORDINATED,STATIC,WANDER,_view
oldpolicy=responder.Responder.policy
oldobs=robust.Robust.observe;oldroute=responder.narrow_route; oldprov=responder.provision
def setup(mode):
    robust.Robust.observe=oldobs
    responder.narrow_route=oldroute
    responder.provision=oldprov
    responder.Responder.policy=oldpolicy
    if mode=='base':return
    if mode=='pocket':
        from corridor import guard
        def wrapped(a,z,remaining):
            old=oldpolicy(a,z,remaining);v=guard(a,z,old)
            if v!=old:a.last=a.generic.last=v
            return v
        responder.Responder.policy=wrapped
        mode='release'
    if mode in ['joint','interpret','early']:
        robust.Robust.observe=lambda a,z:mixture.observe_alt(a,z,oldobs,'early' if mode=='early' else 'align')
    def route(a,z,remaining):
        alt=a.generic;i=a.i;k=a.k
        if mode in ('passive','short','lost','wide'):
            from mobility import adapt
            a8=adapt(a,z,remaining,mode)
            if a8 is not None:return a8
        if mode in ('flow','edge'):
            from forecast import action
            a8=action(a,z,remaining,mode)
            if a8 is not None:return a8
        if mode=='guard' and alt.n>=40 and alt.error>=.36 and alt.changes<.11*alt.n:
            from passage8 import propose
            a8=propose(a,z,remaining)
            if a8 is not None:return a8
        if mode=='release':
            from passage8 import propose
            a8=propose(a,z,remaining)
            if a8 is not None:return a8
        if mode in ['joint','early']:
            act=mixture.propose(a,z,remaining,'align')
            if act is not None:return act
        if mode=='driver':return alt.ctrl.act(decode(k,z,400-remaining),i)
        if mode=='free':
            if alt.error>.25:
                return alt.ctrl.act(decode(k,z,400-remaining),i)
        if mode=='solo' or (mode=='mixed' and alt.error>.24):
            saved=alt.mode
            alt.mode=STATIC
            alt.plan,alt.solo=getattr(a,'traffic_route',([],[]))
            try:
                act=alt.choose(z,remaining)
                a.traffic_route=(alt.plan.copy(),alt.solo.copy())
                return act
            finally:alt.mode=saved
        return oldroute(a,z,remaining)
    responder.narrow_route=route
