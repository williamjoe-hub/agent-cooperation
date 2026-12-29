"""Headroom diagnostic: can one cook deliver another order assuming unobstructed shortest trips?"""
import duel27
from bench27 import *
from rescue27 import direct
from functools import lru_cache
def one(study,m,tag='base'):
    _,spec=geometry(study,m);k=kitchen(initial(spec,51))
    for g,peers in names(study,m).items():
        if g not in ('fresh','freshmid','rule','ppo','mid','cold','pg','bc'):continue
        totals=[]
        for n in peers:
            fp=path(tag,m,n,study).with_suffix('.npz')
            if not fp.exists():continue
            episodes=tr(tag,m,n,study)
            for x in episodes:
                reward=x[:,10];zero=400-int(np.where(reward)[0][-1])-1 if reward.any() else 400
                head=[0,0,0]
                for remain in range(min(42,zero),0,-3):
                    a=x[400-remain].tolist()
                    if a[11]>4:continue
                    items=tuple((v%82,(3,5,9)[v//82])for v in a[20:20+a[11]])
                    u=direct(k,a[0],a[2],tuple(a[4:6]),items,0)[0]
                    if u<=remain:
                        head[0]=1
                        if direct(k,a[0],a[2],tuple(a[4:6]),items,a[1]//4)[0]<=remain:head[1]=1
                        if u<=remain-3:head[2]=1
                totals.append([zero,*head])
        if totals:print(study,m,g,len(totals),np.array(totals).sum(0)[1:].tolist(),round(np.mean(totals,0)[0],1),flush=True)
if __name__=='__main__':
    guard(3880)
    for m in map(int,sys.argv[2:]):one(sys.argv[1],m)

