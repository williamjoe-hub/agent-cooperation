from b26 import *
from galley26 import Galley
from sprout25 import load
from dynamics import encode
def install(tag):
    # warm network and rule network checkpoint, mode options
    name,when,slug,at,config,*extras=tag.split('_')
    cfg=int(config)
    def weights(slot,epoch):
        if slot=='none':return None
        return load(W/'act'/slot/f'net{epoch}.npz')
    warm=weights(name,when);rule=weights(slug,at)
    if extras:
        if extras[0].startswith('watch'):
            from watchpilot26 import Pilot as Transit,readchart,Track
        else:
            from transpilot26 import Transit,readchart,Track
        charts=readchart(W/'act'/extras[0],int(extras[1]))
    prior=submission.Episode.act
    def act(e,obs):
        if e.surface24!=9:return prior(e,obs)
        t=obs['step'];i=e.role;z=encode(e.k,obs)
        if not hasattr(e,'galley26'):e.galley26=Galley(e.k,z,i)
        a=e.galley26
        if extras:
            if not t:a.see=Track();a.transit=Transit(charts,int(extras[2]))
            a.see.observe(e.k,z,i,t)
        if t:a.note(z,a.prior_move,t)
        if a.policy is None and not e.active and t>=7:
            s=e.sense24;loss=min(s.loss);t0=t-1
            if rule is not None and t>=13 and loss<=.075*t0+.55 and sum(s.prob[:3])>.4:
                a.policy=rule;a.strong=True
            elif warm is not None:
                mode=getattr(getattr(e,'rotor25',None),'mode25',None)
                if cfg==0:
                    yes=mode is not None
                elif cfg==1:yes=t>=14 and loss>.125*t0+.6
                elif cfg==2:yes=t>=22 and loss>.11*t0 and a.total[1][0]>0
                elif cfg==3:yes=t>=12 and loss>.125*t0 and a.total[1][0]>0
                elif cfg==4:yes=mode is not None or (t>=18 and loss>.11*t0 and a.total[1][0]>0)
                elif cfg==5:yes=t>=14 and a.total[1][0]>0 and sum(s.prob[:3])<.35
                else:yes=False
                if yes:a.policy=warm
            if a.policy is not None:
                e.debug25=dict(strong=a.strong,t=t,loss=loss)
        if a.policy is None:u=prior(e,obs)
        else:
            e.mode25=11 if a.strong else 12
            u=a.transit.step(a,a.see,z,t)if extras and a.strong else None
            if u is None:u=a.pick_task(z,t,a.policy)
            if extras and a.strong and t==399:
                e.debug25.update(used=a.transit.used,miss=a.transit.miss,kind=a.transit.kind)
        if extras:a.see.last=u
        a.prior_move=u
        return int(u)
    submission.Episode.act=act

