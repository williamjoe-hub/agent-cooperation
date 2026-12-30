"""Try late changes to public inference without modifying any frozen archive."""
import launch29,launchtest29,router27,onward29,arrange29,lanes29,trials29,pantry29,history29
from common29 import *
from functools import lru_cache
from sprout25 import load
from branchlearn29 import anchor
@lru_cache(16)
def get(label):
    return load(anchor(7,label))
def install(submission,args):
    cfg={};sets={}
    for arg in args:
        tag,*more=arg.split('_')
        kind=tag[0];m=int(tag[1:])
        if kind=='L':
            model,mode,level=more
            lanes29.OPTIONS[m]=model,int(mode),int(level)
        elif kind=='T':
            model,cutoff,slope=more
            trials29.OPTIONS[m]=model,float(cutoff),float(slope)
        elif kind=='O':
            model,method,*ps=more
            cfg[m]=(model,*map(int,ps))
            sets[m]=int(method)
        else:raise ValueError(arg)
    orig=launch29.promote
    def promote(m,s,w,t,form):
        r,b,p,g,c=map(float,s)
        if form==11:return g<.14
        if form==12:return p>.70
        if form==13:return g<.10 and c<.18
        if form==14:return p>.78 and g<.055
        return orig(m,s,w,t,form)
    class Cooker(launch29.Pioneer):
        def __init__(self,e,z,config):
            super().__init__(e,z,config)
            m=e.surface24
            kind=sets[m]
            lib=history29 if kind==0 else onward29 if kind==1 else arrange29 if kind==2 else None
            if lib is not None:
                self.probe=(lib.Room if m==9 else lib.Hall)(e.k,z,e.role,m)
            else:
                pantry29.MODES[m]=kind
                self.probe=pantry29.Pantry(e.k,z,e.role,m)
    launch29.promote=promote;launch29.policy=launchtest29.policy
    lanes29.drive=get;trials29.model=get
    router27.choose=lanes29.choose
    trials29.default=lanes29.choose
    launch29.choose=trials29.choose
    router27.Course=lambda e,z:Cooker(e,z,cfg[e.surface24])if e.surface24 in cfg else launch29.Course(e,z)

