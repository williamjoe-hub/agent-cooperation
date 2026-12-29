"""Freeze part of the same preexisting public-map BC training bank as a likelihood estimator."""
import numpy as np
from estimate import models,D
def build():
    out={}
    for i,group in enumerate(models()):
        for j,q in enumerate((0,3,5)):
            weights,temp,noise=group[q]
            n=f'p{i}_{j}_'
            out.update({n+str(k):v for k,v in enumerate(weights)})
            out[n+'scale']=np.array((temp,noise),'f')
    np.savez_compressed(D/'fresh.npz',**out)
    print((D/'fresh.npz').stat().st_size)
if __name__=='__main__':build()
