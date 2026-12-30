def install(submission,args):
    import wood30 as h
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

