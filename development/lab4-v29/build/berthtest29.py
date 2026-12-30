"""Test handoff models in the complete decision hierarchy, keeping the learned-partner gate intact."""
from common29 import *
from shelf29 import Quay
import dockplus26,chain27
from bay26 import arrangement
from sprout25 import load
from functools import lru_cache
@lru_cache(4)
def policy(tag):return load(BUILD/'nets'/tag)
def install(submission,args):
    a,b,mode=args
    dockplus26.Bay=Quay
    paths={'stock':f'jetty/net{a}.npz','dish':f'harborlight/net{b}.npz'}
    dockplus26.load=lambda name:policy(paths[Path(name).stem.split('_')[-1]])
    original=dockplus26.route
    def gate(controller,w,e,z,t,delta,v):
        if original(controller,w,e,z,t,delta,v):return True
        if mode=='same' or not hasattr(controller,'vote'):return False
        r,b,l=controller.vote
        if w.strong(5)or min(w.bad)<max(3,t*.105):return False
        if mode=='faster':return r<.12 and b<.31 and l>.78
        if mode=='faster2':return r<.12 and b<.40 and l>.62
        if mode=='faster3':return r<.15 and b<.46 and l>.50
        return False
    dockplus26.route=gate

