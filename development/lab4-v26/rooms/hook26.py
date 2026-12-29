from b26 import *
from watchpilot26 import Pilot,readchart,Track
from galley26 import Galley
from sprout25 import load
from dynamics import encode
def install(tag):
    _,folder,opt,style,begin=tag.split('-')
    charts=readchart(W/'act'/folder,int(opt))
    prior=submission.Episode.act
    def act(e,obs):
        if e.surface24!=9:return prior(e,obs)
        t=obs['step'];z=encode(e.k,obs);i=e.role
        if not t:
            a=e.watch26=Galley(e.k,z,i);a.log=Track()
            a.pilot=Pilot(charts,int(style))
        a=e.watch26
        if t:a.note(z,a.prior_move,t)
        a.log.last=a.prior_move;a.log.observe(e.k,z,i,t)
        active=e.active
        u=prior(e,obs)
        if t>=int(begin) and not active and a.log.strong():
            v=a.pilot.step(a,a.log,z,t)
            if v is not None:
                u=int(v);e.sense24.sent(u)
                e.response.reset_motion()
                e.exchange.clear()
                if hasattr(e,'room_r24'):e.room_r24.last=u
                e.mode25=22
        if t==399:e.debug25=dict(used=a.pilot.used,miss=a.pilot.miss,kind=a.pilot.kind,terminal=a.pilot.finish)
        a.prior_move=u
        return u
    submission.Episode.act=act

