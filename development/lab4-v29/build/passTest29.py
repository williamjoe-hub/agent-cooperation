from common29 import *
import handover29
from functools import lru_cache
def install(submission,args):
    tag,mode=args
    old=submission.Episode.act
    handover29.net=lru_cache(4)(lambda name:handover29.load(BUILD/'nets/pass8'/('net'+name+'.npz')))
    def act(e,o):
        if e.surface24!=8:return old(e,o)
        return handover29.run(e,o,old,tag,int(mode))
    submission.Episode.act=act

