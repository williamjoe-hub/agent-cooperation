"""Handoff study only; deployment loads its fixed policy directly."""
from pathlib import Path
from functools import lru_cache
import numpy as np
def install(submission,args):
    import sys
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import dockplus26 as d,banyan30
    opts={}
    for item in args:
        key,name,mix,delay=item.split('_')
        opts[int(key)]=(name,int(mix),int(delay))
    @lru_cache(4)
    def weights(k):
        key=k.rstrip('0123456789')
        with np.load(Path(__file__).resolve().parents[1]/'nets'/key/f'net{k[len(key):]}.npz')as x:
            return tuple(x[n]for n in 'AaBbCc')
    banyan30.weights=weights
    old=d.choose
    d.choose=lambda e,o,prev,load,v=2:banyan30.choose(e,o,prev,load,v,old,opts)

