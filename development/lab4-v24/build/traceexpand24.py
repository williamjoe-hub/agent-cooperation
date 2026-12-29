"""Generate independent, variable-length observable behavior traces versus controller styles."""
from lab24 import *
from scratchbench24 import Actor
from dynamics import initial,encode,step,decode
from core import kitchen,Controller
from cross import predict
from functools import lru_cache
import argparse
def samples(m):
    return (['pg24_%d'%i for i in range(11,18)]
      +['wide-%d-%d'%(i,h)for i,epochs in ((3,(64,120,168,200)),(4,(104,152,200)))for h in epochs]
      +['%s-%d-%d'%(k,i,h)for k in ('serve','supply') for i in (0,1) for h in (80,128,168)]
      +['scratch-2-%d'%h for h in (32,64,96)])
def gather(job):
    m,name,cnt,h,tag=job
    folder=D/'records'/tag
    path=folder/f'{m}_{name}.npz'
    if path.exists():return
    spec=public()[m];k=kitchen(initial(spec,0))
    data=np.zeros((2,cnt,h,11),'u4')
    for i in (0,1):
        seeds=[45116349+593*m+53*x+471*i for x in range(cnt)]
        vs=[s+2-i for s in seeds];partner=opponent(name,m,vs,1-i) if name.startswith('pg') else Actor(m,name,vs,1-i)
        obs=[initial(spec,s)for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        ctrls=[Controller(j%6,True,bool(j%3),s)for j,s in enumerate(seeds)]
        z=[encode(k,o)for o in obs]
        for t in range(h):
            vs=partner.act_batch(obs)
            for j,state in enumerate(z):
                u=ctrls[j].pair(obs[j])[i] if j%4 else predict(k,state,i,j%3)
                v=vs[j]
                s,r=step(k,state,*((v,u)if i else (u,v)))
                items=sum((f+128*(w==5))<<(j*8)for j,(f,w)in enumerate(state[5][:4]))
                data[i,j,t,:]=[state[i],state[1-i],state[2+i],state[3-i],state[4][0],state[4][1]if len(state[4])==2 else 23,items,len(state[5])+10*any(w==9 for f,w in state[5]),u,v,r]
                z[j]=s;obs[j]=decode(k,s,t+1)
    np.savez_compressed(path,z=data)
    print(m,name, int(data[...,10].sum()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--cnt',type=int,default=5)
    p.add_argument('--h',type=int,default=205)
    p.add_argument('--tag',default='expanded')
    c=p.parse_args()
    (D/'records'/c.tag).mkdir(exist_ok=True,parents=True)
    todo=[(m,n,c.cnt,c.h,c.tag)for m in c.maps for n in samples(m)]
    if c.jobs>1:
        with ProcessPoolExecutor(c.jobs)as pool:list(pool.map(gather,todo))
    else:list(map(gather,todo))

