from common29 import *
from functools import lru_cache
import router27,closing29
from sprout25 import load
@lru_cache(12)
def project(label):
    tag=label.rstrip('0123456789')
    return load(BUILD/'nets'/tag/('net'+label[len(tag):]+'.npz'))
def install(submission,args):
    specs={}
    for k in args:
        m,name,at,flag,*extra=k.split('_')
        specs[int(m)]=(name,int(at),int(flag),int(extra[0]) if extra else 0)
    closing29.policy=project
    router27.Course=lambda e,z:closing29.Closer(e,z,specs[e.surface24])if e.surface24 in specs else closing29.Course(e,z)

