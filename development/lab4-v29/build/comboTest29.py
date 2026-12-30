from common29 import *
import launch29,router27,onward29,pantry29,launchtest29
def install(submission,args):
    configs={}
    extended=set()
    for item in args:
        m,model,method,*params=item.split('_')
        m=int(m);method=int(method)
        configs[m]=(model,*map(int,params))
        if method:
            extended.add(m)
            if method!=1:pantry29.MODES[m]=method
    def picker(k,z,i,m):
        if m in pantry29.MODES:cls=pantry29.Pantry
        elif m in extended:cls=onward29.Room if m==9 else onward29.Hall
        else:cls=onward29.Tower if m==9 else onward29.Orbit
        return cls(k,z,i,m)
    launch29.Hall=launch29.Room=picker
    launch29.policy=launchtest29.policy
    router27.Course=lambda e,z:launch29.Pioneer(e,z,configs[e.surface24])if e.surface24 in configs else launch29.Course(e,z)

