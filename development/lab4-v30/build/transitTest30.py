"""Run a task manager with any of the learned motion heads, retaining activation time on development maps."""
from pathlib import Path
from functools import lru_cache
import numpy as np
def install(submission,args):
    import sys
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import transit30,odyssey30,wake30,strait30,junction30,helm30,profile29 as w
    active={}
    for tag in args:
        m,key,mix,mode=tag.split('_')
        active[int(m)]=(key,int(mix),int(mode))
    @lru_cache(10)
    def weights(key):
        root=Path(__file__).resolve().parents[1]/'nets'
        n=key.rstrip('0123456789')
        with np.load(root/n/('net'+key[len(n):]+'.npz'))as f:
            return tuple(f[k]for k in 'AaBbCc')
    for h in (transit30,odyssey30,wake30,strait30,junction30,helm30):h.weights=weights
    prior=w.play
    def run(e,o,old,config,choices):
        m=w.family(e.k)
        if m in active and e.response.unseen:
            cfg=active[m]
            h=transit30 if len(weights(cfg[0])[0])==1792 else odyssey30 if len(weights(cfg[0])[-1])==256 else {640:helm30,896:junction30,1088:strait30,1408:wake30}[len(weights(cfg[0])[0])]
            a=h.apply_trip(e,o,old,m,cfg)
            trip=e.journey29
            if trip.at==o['step']:e.debug26={'start30':trip.at}
            return a
        return prior(e,o,old,config,choices)
    w.play=run

