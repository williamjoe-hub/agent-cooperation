from b26 import *
from galley26 import Galley
from port26 import Port
from compass26 import Compass,proba,get,TICKS
from sprout25 import load
from dynamics import encode

def option(name):
    if name=='none':return None
    group,stamp=name.split('_')
    return load(W/'act'/group/f'net{stamp}.npz')
def install(tag):
    _,name,threshold,config,*rest=tag.split('-')
    strong=option(name);cut=float(threshold)*.01;mode=int(config)
    net=get(W/'fit/gate26.npz')
    actor=Galley if name.startswith('tee')else Port
    prior=submission.Episode.act
    def act(e,obs):
        if e.surface24!=9:return prior(e,obs)
        t=obs['step'];z=encode(e.k,obs);i=e.role
        if t==0:
            a=e.scout26=actor(e.k,z,i)
            a.reader=Compass();a.stop26=False
        a=e.scout26
        if t:a.note(z,a.prior_move,t)
        if a.policy is None and not a.stop26:
            r=a.reader;w=r.log
            r.observe(e.k,z,i,a.prior_move,t)
            if not e.active and t in TICKS:
                y=proba(net,r.features(z,i,t))
                bad=min(w.bad);ll=max(w.ll)
                cond=bad>.09*t+.4 or ll<-.55*t-2
                threshold=cut
                if mode in (1,3):cond=bad>.13*t+.4 or ll<-.72*t-2
                if mode==4:cond=bad>.1*t+.15
                if mode==5:cond=t>=14 and bad>.08*t+.3
                if mode==7:cond=bad>.08*t
                if mode==9:cond=t>=14
                if mode in (2,3):cond=cond and (a.total[1][0] or a.total[1][2])
                if mode==6:cond=cond and (w.fetched or w.fed) and t>=16
                if cond and y[0]>=threshold:
                    a.policy=strong
                    e.debug25=dict(start=t,prob=y.tolist(),bad=bad,kind=name)
                if t>=TICKS[-1]:a.stop26=True
        if a.policy is None:u=prior(e,obs)
        else:
            e.mode25=12
            u=a.pick_task(z,t,a.policy)
        a.prior_move=int(u)
        return int(u)
    submission.Episode.act=act

