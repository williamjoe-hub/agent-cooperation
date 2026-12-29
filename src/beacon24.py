"""Estimate a distribution over observable cooking styles from this episode only."""
from functools import lru_cache
import numpy as np
import sense24, identify24

def inputs(k,s,r,w):
    t=r.t
    past=identify24.features(t,r.fit.n,r.fit.cum,s.loss,s.prob,s.features(k))
    evidence=w.stat.features()
    vals=[min(1.,max(0.,(t-x)/t)) for x in (w.fedat,w.cupat,w.servedat)]
    work=[w.fed,w.held,w.drop,w.cups,w.takes,w.sold]
    ratios=[min(2.,10.*x/t) for x in work]
    return past+evidence+vals+ratios+[x>0 for x in work]+[w.since/t,w.static/t,w.frozen/t,w.first==3,w.first==5, min(1.,w.stat.examples/50)]
@lru_cache(1)
def model(p):
    with np.load(p,allow_pickle=False)as f:
        return tuple(tuple(f[str(i)+k] for k in 'AaBbCc')for i in range(len(f.files)//6))
def score(e,s,r,w):
    if r.t<6:return (0.,)*6
    if not hasattr(w,'beacon')or r.t<40 or r.t%4==0:
        net=model(e.root24/'beacon24.npz')
        x=np.asarray(inputs(e.k,s,r,w),dtype='f')
        votes=[sense24.inference(nn,x)for nn in net]
        w.beacon=tuple(sum(v)/len(net)for v in zip(*votes))
    return w.beacon

