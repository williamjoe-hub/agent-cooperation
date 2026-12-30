from common29 import *
import remote29
def table(k,m):
    f=BUILD/'rail'/k/f'm{m}.npz'
    return f if f.is_file()else OLDB/'rail'/k/f'm{m}.npz'
def install(submission,args):
    ep=submission.Episode
    if not hasattr(ep,'orig29'):ep.orig29=ep.act
    prior=ep.orig29
    remote29.table=table
    opts={}
    for x in args:
        m,k,t,v,s=x.split('_')
        opts[int(m)]=(k,int(t),int(v),int(s))
    def play(e,o):
        if e.surface24 not in opts:return prior(e,o)
        return remote29.go(e,o,prior,opts[e.surface24])
    ep.act=play
