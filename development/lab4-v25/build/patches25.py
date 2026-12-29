"""Runtime substitutions for offline development only."""
from lab25 import *
def install(tag):
    import submission,track25,rail25
    old=submission.Episode.act
    kind,key,v,*more=tag.split('+')
    version=int(v)
    if kind=='rail':
        def trial(e,o):
            m=e.surface24
            if m is None:return old(e,o)
            f=D/'rail'/key/f'm{m}.npz'
            return rail25.trial(e,o,old,f,version)
    elif kind=='custom':
        module=importlib.import_module(key)
        def trial(e,o):
            return module.trial(e,o,old,version,more)
    else:raise ValueError(kind)
    submission.Episode.act=trial
