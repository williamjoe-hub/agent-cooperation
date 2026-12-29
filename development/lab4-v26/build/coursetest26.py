"""Development only. Move onto the new activity predictor at the first divergence past t=21."""
import sys
from pathlib import Path
d=Path(__file__).parent
sys.path.insert(0,str(d.parent/'rooms/release/agent'))
from look26 import Partner,Room
from sprout25 import load
from track25 import entry,override
from forkact25 import choose
from dynamics import encode
from chamber26 import control
from functools import lru_cache

TRIAL={1:'bean',3:'scone',6:'maple',7:'blossom',9:'thicket',4:'pottery',5:'mint',0:'cumin'}
@lru_cache(20)
def trained(m,epoch):
    return load(d/'act'/TRIAL[m]/('net'+str(epoch)+'.npz'))

def trial(e,o,old,v,more):
    m=e.surface24;t=o['step']
    z=encode(e.k,o)
    if t==0:
        e.cloner=(Room if m==9 else Partner)(e.k,z,e.role)
        e.watching=True
    a=e.cloner
    if t:a.note(z,e.last26,t)
    if not e.active and t>=int(more[0]):
        e.last26=choose(a,z,t,trained(m,v),int(more[1]))
        return override(e,e.last26)
    if m==9:e.last26=control(e,o,type(e).prior25)
    else:e.last26=old(e,o)
    return e.last26

