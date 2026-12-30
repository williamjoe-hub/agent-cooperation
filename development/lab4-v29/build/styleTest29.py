from common29 import *
import tides27,journey29,waytest29,profile29
from functools import lru_cache
from arrival25 import bank
@lru_cache(2)
def models(kind):return tuple(bank(BUILD/'habits'/f'{kind}{i}.npz')for i in range(3))
def install(submission,args):
    choices={}
    for setting in args:
        idx,name,view,mode=setting.split('_')
        choices[int(idx)]=(name,int(view),int(mode))
    journey29.weights=waytest29.weights
    profile29.models=models
    tides27.play=lambda e,o,old,cfg:profile29.play(e,o,old,cfg,choices)

