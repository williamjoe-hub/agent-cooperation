"""Compile two independent paths into a joint skill on the public shared-stove board."""
from setup30 import *
from startcalc30 import collect
from dynamics import step
from functools import lru_cache
from collections import Counter
import ctypes as ct,itertools,argparse
DIR=HOME/'duet'
@lru_cache(1)
def situation(m=3):
    k,_=collect(m)
    distance=np.full((324,324),999,'i')
    actions={}
    for s in sorted(k.moves):
        bfs=[s];path={s:()}
        for q in bfs:
            actions[s,q]=path[q]+(5,);distance[s,q]=len(actions[s,q])
            for a,v in enumerate(k.moves[q][:4]):
                if v not in path:path[v]=path[q]+(a,);bfs.append(v)
    return k,distance,actions
def setup(k,mode):
    slots=[];masks=np.zeros(334,'i')
    def add(c,code):
        for s,d in sorted(k.dist[c].items()):
            if d==1:
                slots.append([s,code])
                if code>=6:masks[10+s]=1
    for c in k.onions:add(c,1)
    for c in k.plates:add(c,2)
    for c in k.goals:add(c,3)
    for j,c in enumerate(k.pots):add(c,4+j)
    for j,(c,mask) in enumerate(mode.items()):
        masks[j]=mask
        add(c,6+j)
    return np.array(slots,'i'),masks
@lru_cache(3000)
def run_path(s,q):
    return situation()[2][s,q]
def build(start,plan):
    schedule=np.full((400,2),4,'u1')
    for i,s in enumerate(start):
        last=-1
        for t in np.where(plan[:,i]>=0)[0]:
            dest=plan[t,i]
            seq=run_path(int(s),int(dest));assert len(seq)<=t-last
            schedule[t-len(seq)+1:t+1,i]=seq
            s=dest;last=t
    return schedule
def run(a):
    budget(a.guard)
    k,dist,actions=situation(a.m)
    starts=np.array([(s,q)for s in sorted(k.moves)for q in sorted(k.moves)if s//4!=q//4],'i')
    mode={int(a):int(b)for a,b in (q.split('_') for q in a.sites)}
    opts,mask=setup(k,mode)
    result=np.zeros((len(starts),a.target),'i')
    plan=np.full((len(starts),400,2),-1,'i2');stats=np.zeros(3,'i')
    dll=ct.CDLL(str(P/'duet30.dll'));fn=dll.duet30
    U=ct.c_void_p;I=ct.c_int
    fn.argtypes=[U,U,U,I,I,I,U,I,U,U,U];fn.restype=I
    tick=time.perf_counter()
    rc=fn(dist.ctypes.data,opts.ctypes.data,mask.ctypes.data,len(opts),a.cap,len(starts),starts.ctypes.data,a.target,result.ctypes.data,plan.ctypes.data,stats.ctypes.data)
    print(a.name,'time',round(time.perf_counter()-tick,3),'nodes',stats.tolist(),'code',rc,flush=True)
    if rc==1:return
    assert not rc,rc
    scores=(result<=400).sum(1)
    print(a.name,'distribution',Counter(scores.tolist()),'average',scores.mean().round(4),'target',np.min(result,0)[-4:],flush=True)

    path=DIR/f'bound{a.m}_{a.name}.npz'
    np.savez_compressed(path,starts=starts,time=result,plan=plan[:,:4,:])
    t=result[:,a.target-1]
    print('target',a.target,'times',np.unique(t,return_counts=True),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('name')
    p.add_argument('--sites',nargs='*',default=[]);p.add_argument('--swap',action='store_true')
    p.add_argument('--cap',type=int,default=1100000);p.add_argument('--target',type=int,default=29);p.add_argument('--guard',type=int,default=2000)
    run(p.parse_args())

