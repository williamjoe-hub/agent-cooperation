"""Try a ring controller without touching the baseline."""
from functools import lru_cache
from pathlib import Path
import numpy as np
def install(submission,args):
    import sys
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import wheel30 as h
    import profile29
    ring={};settings={}
    for text in args:
        if text.startswith('new_'):
            _,key,mix,code=text.split('_')
            ring[1]=(key,int(mix),int(code))
        else:
            m,key,mix,mode,after=text.split('_')
            settings[int(m)]=(key,int(mix),int(mode),int(after))
    @lru_cache(10)
    def weights(key):
        root=Path(__file__).resolve().parents[1]/'nets'
        n=key.rstrip('0123456789')
        with np.load(root/n/('net'+key[len(n):]+'.npz'))as f:
            return tuple(f[k]for k in 'AaBbCc')
    h.weights=weights
    prev=profile29.play
    def unseen(e,o,old,config,choices):
        m=profile29.family(e.k)
        if m in ring and e.response.unseen and h.supported(e.k):
            a=h.apply_trip(e,o,old,m,ring[m])
            if e.journey29.at==o['step']:e.debug26={'start30':o['step']}
            return a
        return prev(e,o,old,config,choices)
    if ring:profile29.play=unseen
    prior=submission.Episode.act
    def known(e,o):
        a=h.play(e,o,prior,settings)
        if hasattr(e,'circular30') and e.circular30.at==o['step']:e.debug26={'start30':o['step']}
        return a
    if settings:submission.Episode.act=known

