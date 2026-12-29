"""Estimate the benefit of consulting a response table on top of the frozen option policy."""
from splice28 import *
import numpy as np
def evidence(m):
    cover=[]
    for st in ('chalk','stove'):
        d=openfile(m,st)
        new=predict(d['x'],bank(D27/'listen27.npz'))
        idx=ticks(m,d,[PAIR[m]])[0]
        prefix=f'{m}_{st}_'+SOURCES[m][0].replace(':','_')+'_'
        folder=ROOT/'replay'/'splice28'
        with np.load(folder/f'{prefix}skip_{PAIR[m]}_0.npz')as f:
            ref=f['d']+f['y'];g=f['g'];n=len(ref);peers=f['names']
        idx=idx[:n];p=np.arange(n);j=np.minimum(idx+2,len(TICKS)-1)
        stats=np.c_[new[p,j],d['q'][p,j],d['f'][p,j],idx<len(BREAKS)]
        changes={}
        for path in folder.glob(f'{prefix}*_{PAIR[m]}_*.npz'):
            suffix=path.stem[len(prefix):]
            with np.load(path)as z:
                assert np.array_equal(z['names'],peers)
                changes[suffix]=z['stats'][:,0]-ref
        cover.append((stats,changes,g,peers,ref))
    a,b=cover
    return np.vstack((a[0],b[0])),{k:np.r_[v,b[1][k]]for k,v in a[1].items()if k in b[1]},np.r_[a[2],b[2]],np.r_[a[3],b[3]],np.r_[a[4],b[4]]
def conditions(x):
    r,b,p,g,c=x[:,:5].T
    return [p>.54,p>.75,p>.4,p>.82,(p>.45)&(g<.055)&(c<.3),p+c<5,(p>.6)&(c<.22)&(g<.08),(p>.38)&(c<.48)]
def report(m,n=3):
    x,d,g,a,b=evidence(m)
    cats=['mid','ppo','pg','cold','fresh','freshmid']
    vals=[]
    for mode,mask in enumerate(conditions(x)):
        for name,z in d.items():
            if 'skip' in name:continue
            v=z*mask
            total=[int(v[g==group].sum())for group in cats]
            zeros=int(np.sum(b+v==0)-np.sum(b==0))
            by=np.array([int(v[a==q].sum())for q in np.unique(a)])
            rank=np.array(total)@[1,.6,.5,.67,1.4,1.4]-zeros*6-max(by)*.5+min(by)*.85
            vals.append((round(float(rank)),mode,name,total,zeros,(int(sum(by>0)),int(sum(by<0)))))
    print(m,*(s for s in sorted(vals,reverse=True)[:n]))
    return vals
if __name__=='__main__':
    for m in (1,4,6,7,9):report(m)
