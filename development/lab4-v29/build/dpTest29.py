from common29 import *
import conductor29
def locator(tag,m):
    f=BUILD/'rail'/tag/('m%d.npz'%m)
    return f if f.is_file()else OLDB/'rail'/tag/f'm{m}.npz'
def install(submission,args):
    choices={}
    for spec in args:
        m,t,d,s=spec.split('_')
        choices[int(m)]=(t,int(d),int(s))
    ep=submission.Episode
    if not hasattr(ep,'initial29'):ep.initial29=ep.act
    prior=ep.initial29
    conductor29.table=locator
    def act(e,o):
        if e.surface24 not in choices:return prior(e,o)
        return conductor29.action(e,o,prior,choices[e.surface24])
    ep.act=act

