import sys
from pathlib import Path
from functools import lru_cache
d=Path(__file__).parent
sys.path.insert(0,str(d.parent/'rooms/release/agent'))
from swift26 import play
from march26 import trial as march
import clockwork26,chamber26
@lru_cache(32)
def params(name):
    if name=='moves':return d/'clues/moves.npz'
    if name=='switch' or name.startswith('grid'):return d/'signals'/(name+'.npz')
    if name=='arrival10':return d.parent/'base/fit25_arrival10.npz'
    tag=name.rstrip('0123456789')
    return d/'act'/tag/('net'+name[len(tag):]+'.npz')
def base(e,o,old,v):
    m=e.surface24
    if m==9:
        if v==3:return chamber26.control(e,o,type(e).prior25)
        return clockwork26.control(e,o,type(e).prior25,lambda n:params('station800'),1)
    if m==6:return old(e,o)
    return march(e,o,old,1,[])
def trial(e,o,old,v,more):
    return play(e,o,lambda e,o:base(e,o,old,v),params,v)

