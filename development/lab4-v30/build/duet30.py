"""Compile two independent paths into a joint skill on the public shared-stove board."""
from setup30 import *
from startcalc30 import collect
from dynamics import step
from functools import lru_cache
from collections import Counter
import ctypes as ct,itertools,argparse
DIR=HOME/'duet'
@lru_cache(1)
def situation():
    k,_=collect(3)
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
    k,dist,actions=situation()
    side=sorted(j for j in k.moves if j//4%9>4)
    left=sorted(j for j in k.moves if j//4%9<4)
    group=[side,left]
    if a.swap:group.reverse()
    starts=np.array(list(itertools.product(*group)),'i')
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
    table=[]
    for j,(start,route)in enumerate(zip(starts,plan)):
        policy=build(start,route);order=0
        z=(*map(int,start),1,1,(23,23),())
        for t,(u,v)in enumerate(policy.tolist()):
            prev=z;z,r=step(k,z,u,v);order+=r
            for i,act in enumerate((u,v)):
                if act==5:assert z[2+i]!=prev[2+i],(j,t,i,prev,z,start)
        assert order==scores[j],(j,order,scores[j])
        table.append(policy[:,0]*6+policy[:,1])
    DIR.mkdir(exist_ok=True)
    f=DIR/(a.name+'.npz')
    params=dict(sites=mode,flip=a.swap,code=memo([P/n for n in ('duet30.py','duet30.cpp','duet30.dll')]),map=public()[3]['map_hash'])
    if f.exists():assert read(f.with_suffix('.json'))['sha']==sha(f)
    else:
        np.savez_compressed(f,starts=starts.astype('i2'),scores=scores.astype('u1'),steps=np.stack(table),time=result)
        save(f.with_suffix('.json'),dict(**params,sha=sha(f),count=len(table),mean=scores.mean(),elapsed=round(time.perf_counter()-tick,3)))
    print('replay checked',len(table),'games',len(table)*400,'turns',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--sites',nargs='*',default=[]);p.add_argument('--swap',action='store_true')
    p.add_argument('--cap',type=int,default=1100000);p.add_argument('--target',type=int,default=29);p.add_argument('--guard',type=int,default=2000)
    run(p.parse_args())

