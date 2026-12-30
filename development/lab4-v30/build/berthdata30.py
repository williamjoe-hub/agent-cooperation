"""Observation prefixes from the training population for learning how to release stalled exchanges."""
from setup30 import *
import argparse
from vbench30 import load_model,s
import oartrain30 as peer
def names(m,mode):
    sets=[]
    for j in ([0,1,2,3,4,5,6] if mode=='first' else [36,37,42,43,45,46,47,48,52,53,54,55,56,57,58,59,60,61,62,63]):
        for t in ([32,64,96,128,160] if mode=='first' else [48,96,160,192]):
            name=f'live{j}-{t}'
            if peer.allowed(m,name)and peer.locate(m,name).is_file():sets.append(name)
    return sets
def batch(m,kind,n,seed,guard):
    budget(guard)
    tag='dory'
    agent,key,src=load_model(tag)
    bench=s.bench25
    bench.file=peer.locate;bench.public=public
    dst=HOME/'work'/'berth'/str(m)
    dst.mkdir(exist_ok=True,parents=True)
    ns=names(m,kind)
    print('training peers',kind,len(ns),flush=True)
    for j,name in enumerate(ns):
        f=dst/(name+'.npz');a=f.with_suffix('.json')
        cfg={'agent':key,'peer':sha(peer.locate(m,name)),'index':j,'n':n,'seed':seed,'engine':sha(D26/'bench25.py')}
        if a.exists():
            stat=read(a);assert cfg==stat['cfg'] and sha(f)==stat['digest']
            continue
        budget(guard)
        output,h=bench.run_one(agent,bench.Local,m,name,n,seed+8345*j,True)
        assert np.array_equal(h[...,10].sum(2),output['orders'])
        np.savez_compressed(f,tr=h)
        save(a,dict(cfg=cfg,name=name,digest=sha(f),seeds=output['seeds'],orders=output['orders']))
        print(m,name,round(float(np.mean(output['orders'])),3),'z',int(np.count_nonzero(h[...,10].sum(2)==0)),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('m',type=int);arg.add_argument('mode',choices=['first','mix'])
    for k,v in dict(n=10,seed=731879,guard=2420).items():arg.add_argument('--'+k,type=int,default=v)
    a=arg.parse_args();batch(a.m,a.mode,a.n,a.seed,a.guard)

