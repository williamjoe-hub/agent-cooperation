from setup30 import *
from starts29 import kitchen,initial,load_library,connect,distance,route,step
import collections,itertools,functools
@functools.lru_cache(1)
def pools():
    return [load_library(src30('dory')/f)for f in ['skills.npz','extra10.npz','cycle12.npz','shortcuts24.npz','anchors29.npz']]
def collect(m):
    spec=public()[m];o=initial(spec,13);k=kitchen(o)
    head=tuple(map(tuple,o['objects']))
    groups=[lib.get(head,())for lib in pools()]
    return k,groups
def report(m):
    k,groups=collect(m)
    entries=list(itertools.chain.from_iterable(groups))
    poses=np.array([p for p in itertools.permutations(sorted(k.moves),2)if p[0]//4!=p[1]//4],'i2')
    best=np.zeros(len(poses),'i2');ex=np.zeros_like(best)
    counts=[];savings=[]
    for pool in groups:
        for (u,v),ts,acts in pool:
            target=len(ts)
            if target<ex.min():continue
            for a,b in ((u,v),(v,u)):
                d=np.array([distance(k,a).get(t,999)for t in range(324)],'i2')
                q=np.array([distance(k,b).get(t,999)for t in range(324)],'i2')
                path=np.maximum(d[poses[:,0]],q[poses[:,1]])
                n=np.searchsorted(ts,400-path,side='right')
                if (a,b)==(u,v):best=np.maximum(best,n)
                ex=np.maximum(ex,n)
        if pool:counts.append([len(pool),round(float(best.mean()),4),max(len(a[1])for a in pool),int(np.min([a[1][-1]for a in pool]))])
    print(m,len(poses),dict(zip(*[v.tolist()for v in np.unique(best,return_counts=True)])),'reverse gain',int((ex-best).sum()),'pool',counts)
if __name__=='__main__':
    for m in range(10):report(m)

