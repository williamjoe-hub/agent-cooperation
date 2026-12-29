"""Train feedback policies with a smoothed empirical posterior over partner trajectories."""
from lab24 import *
from trainclub24 import seed,key_array,makeboard,bank
from study24 import bank as pgBank,names as population
from frontier24 import guard
from learn24 import pgfile
import argparse,subprocess
G=D/'react'
def group(m,variant):
    warm=['pg24_'+str(i) for i in range(11,16)]+pgfiles(m)
    basic=[f'scratch-{s}-{e}'for s in (0,1) for e in (32,64,96)]+[f'wide-3-{e}' for e in (64,120,168,200)]
    roles=[f'{role}-0-{e}' for role in ('serve','supply')for e in (80,128,168)]
    if variant=='standard':return warm[:12]
    if variant=='older':return warm[:5]+warm[7:37:2]
    if variant=='scratch':return basic+roles
    if variant=='flex':return warm[:8]+basic[::2]+roles
    if variant=='steady':return basic+roles[3:]
    if variant=='carry':return basic[::2]+roles[:3]+['wide-3-168','wide-3-200']
    if variant=='hard':
        # Reweight the rare long-blockage patterns without using any held-out teacher.
        from profilepool24 import grid
        people,stop,labels,values=grid(m)
        who=[i for i,n in enumerate(people[:stop])if n.startswith('pg')]
        who=sorted(who,key=lambda i:values[i,:,11].mean(),reverse=True)
        return [people[i]for i in who[:10]]
    if variant.startswith('one'):
        return [warm[int(variant[3:])]]
    raise ValueError(variant)
def anchors(m,names,cap):
    rows,files=seed(['base','style'],m,6)
    keys=[rows['f0']];freq=[rows['f1']]
    for folder in ('expanded','actors'):
        for name in names:
            p=D/'records'/folder/f'{m}_{name}.npz'
            if not p.exists():continue
            with np.load(p)as f:rows=f['z']
            allx=rows.reshape(-1,rows.shape[-1])
            x=allx[allx[:,7]<=3]
            u,c=np.unique(key_array(x),return_counts=True)
            keys.append(u);freq.append(c*4)
            files.append((p.relative_to(D).as_posix(),sha(p)))
    keys,ind=np.unique(np.concatenate(keys),return_inverse=True)
    counts=np.bincount(ind,np.concatenate(freq)).astype('u4')
    order=np.argsort(-counts.astype('i8'),kind='stable')[:cap//4]
    out=np.empty(len(order),dtype='u8,u4,u4')
    out['f0']=keys[order];out['f1']=counts[order];out['f2']=np.arange(len(order))
    return out,files
def train(m,c):
    teachers=group(m,c.blend)
    assert 0<len(teachers)<=20 and len(teachers)==len(set(teachers))
    assert set(teachers).isdisjoint(population(m)[1])
    p=G/f'{c.tag}_{m}_6'
    if p.with_suffix('.json').exists():
        old=read(p.with_suffix('.json'))
        assert old['config']==vars(c) and old['sha']==sha(p.with_suffix('.bin'))
        return
    guard(3020)
    tic=time.perf_counter()
    rows,inputs=anchors(m,teachers,c.cap)
    rows.tofile(p.with_suffix('.src'));pgBank(p.with_suffix('.pg'),m,teachers)
    people={x:sha(pgfile(m,x))for x in teachers}
    desc='1\n'+makeboard(public()[m])+'\n'+bank(6)+'\n'
    rate={0:11,1:12.0,4:7.5,5:8.4,6:9.6,7:9.6,9:5.5}[m]
    args=[D/'grow24.exe',p.relative_to(R),6,c.cap,c.shelves,rate*c.target,c.gamma,c.penalty,c.mode,c.extra,c.phases,c.horizon,c.risk,c.weights]
    with p.with_suffix('.log').open('wb')as f:
        proc=subprocess.run(list(map(str,args)),input=desc.encode(),stdout=f,stderr=subprocess.PIPE,cwd=R)
    if proc.returncode:raise RuntimeError((m,proc.returncode,proc.stderr[-330:]))
    log=p.with_suffix('.log').read_text().splitlines()
    data=dict(m=m,group=6,coding=10,teachers=people,config=vars(c),training_input=inputs,base=ANCHOR,source=sha(D/'grow24.cpp'),script=sha(__file__),extra=sha(D/'persistence24.hpp'),seed_sha=sha(p.with_suffix('.src')),seconds=time.perf_counter()-tic,log=log,sha=sha(p.with_suffix('.bin')))
    save(p.with_suffix('.json'),data)
    print(p.stem,round(data['seconds'],2),log[-4],log[-1],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag');q.add_argument('maps',nargs='+',type=int)
    q.add_argument('--blend',default='standard')
    q.add_argument('--cap',type=int,default=1080000)
    q.add_argument('--shelves',type=int,default=2)
    q.add_argument('--gamma',type=float,default=.991)
    q.add_argument('--penalty',type=float,default=.355)
    q.add_argument('--target',type=float,default=.96)
    q.add_argument('--mode',type=int,default=19)
    q.add_argument('--extra',type=float,default=.008)
    q.add_argument('--phases',type=int,default=4)
    q.add_argument('--horizon',type=int,default=63)
    q.add_argument('--risk',type=float,default=.05)
    q.add_argument('--weights',type=int,default=0)
    c=q.parse_args()
    for m in c.maps:train(m,c)
