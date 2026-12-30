def install(submission,args):
    import berry30 as h
    import numpy as np
    from functools import lru_cache
    from pathlib import Path
    settings={}
    for tag in args:
        m,key,mix,kind,after=tag.split('_')
        settings[int(m)]=(key,int(mix),int(kind),int(after))
    @lru_cache(10)
    def weights(key):
        n=key.rstrip('0123456789')
        with np.load(Path(__file__).resolve().parents[1]/'nets'/n/('net'+key[len(n):]+'.npz'))as f:
            return tuple(f[k]for k in 'AaBbCc')
    h.weights=weights
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:h.play(e,o,old,settings)


    def assessed(e,o):
        a=h.play(e,o,old,settings)
        if hasattr(e,'pilot30') and getattr(e.pilot30,'switch',-1)==o['step']:
            e.debug26={'start30':o['step']}
        return a
    submission.Episode.act=assessed
