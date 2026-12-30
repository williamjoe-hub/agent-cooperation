"""Test an early-game actor using actual observation streams and the frozen base policy."""
from common29 import *
from functools import lru_cache
from branchlearn29 import anchor
from sprout25 import load
import sunrise29
@lru_cache(12)
def weights(key):return load(anchor(7,key))
def install(submission,args):
    for arg in args:
        m,key,gate,limit=arg.split('_')
        sunrise29.STARTS[int(m)]=key,int(gate),int(limit)
    sunrise29.model=weights
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:sunrise29.act(e,o,old)
