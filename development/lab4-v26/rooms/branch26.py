from b26 import *
from director26 import Room
import director26
from compass26 import proba,get
from sprout25 import load
class Probe(Room):
    def choose(self,e,z,t,weights):
        cfg=self.cfg
        i=e.role;r=self.log;w=r.log
        bad=min(w.bad)
        if t<cfg[0] or bad<cfg[1] or bad<=cfg[2]*t+.25:return
        p=proba(get(weights/'gate26.npz'),r.features(z,i,t))
        joint,slow,raw,close,rule=p
        if joint>cfg[3] and joint>cfg[4]*(close+rule) and (w.fetched or w.fed or joint>.70):
            return 'clove'
        if slow>cfg[5] and t>=cfg[6] and (not cfg[7] or raw<.20 and close<.2):
            return 'dock'
        if close>cfg[8] and t>=cfg[9] and max(w.ll)<-.48*t:
            return 'basil'
def install(tag):
    p=tag.split('-')
    c=(20,4,.12,.24,3.,1.1,24,1,1.1,30)
    Probe.cfg=tuple(map(float,p[1:]))+c[len(p)-1:]
    director26.Room=Probe
    orig=submission.Episode.act
    def act(e,o):
        if e.surface24==9:return director26.control(e,o,submission.Episode.prior25)
        return orig(e,o)
    submission.Episode.act=act

