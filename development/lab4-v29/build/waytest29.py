"""Exercise connected-layout alternatives as the actual Agent would run them."""
from common29 import *
import tides27,journey29
from functools import lru_cache
@lru_cache(16)
def weights(name):
    m=name.rstrip('0123456789');q=name[len(m):]
    path=BUILD/'nets'/m/f'net{q}.npz'
    if not path.exists():path=BASE/'src'/f'coral27_{name}.npz'
    return journey29.load(path)
def install(submission,args):
    alter={}
    for setting in args:
        idx,name,view,mode=setting.split('_')
        alter[int(idx)]=(name,int(view),int(mode))
    journey29.weights=weights
    tides27.play=lambda e,o,old,cfg:journey29.play(e,o,old,cfg,alter)

