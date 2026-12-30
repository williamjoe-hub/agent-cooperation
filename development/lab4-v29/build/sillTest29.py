from common29 import *
import skylight28,window28
def install(submission,args):
    ep=submission.Episode
    if not hasattr(ep,'entry29'):ep.entry29=ep.act
    prior=ep.entry29
    opts={}
    for x in args:
        m,k,n,o=x.split('_');opts[int(m)]=(k,n,int(o))
    def act(e,o):
        m=e.surface24
        if m not in opts:return prior(e,o)
        k,n,v=opts[m]
        return (skylight28 if k=='pair'else window28).play(e,o,prior,n,v)
    ep.act=act

