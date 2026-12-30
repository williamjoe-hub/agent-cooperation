from common29 import *
from functools import lru_cache
import router27,launch29
from sprout25 import load
from branchlearn29 import anchor
@lru_cache(20)
def policy(m,key):return load(anchor(m,key))
def install(submission,args):
    mlist,cfg=args
    tags={9:'cedarwood3500',7:'maple4000',6:'birch840',4:'pine3360',1:'anchor'}
    specs={}
    for x in mlist:
        m=int(x);token=cfg.split('_')
        who=token[0]
        key=tags[m] if who=='new' else who
        specs[m]=(key,*map(int,token[1:]))
    launch29.policy=policy
    router27.Course=lambda e,z:launch29.Pioneer(e,z,specs[e.surface24])if e.surface24 in specs else launch29.Course(e,z)

