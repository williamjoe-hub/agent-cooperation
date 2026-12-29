"""Fit late-binding responses from games vs a changing action ensemble."""
from lab24 import *
from dynamics import initial
from core import kitchen
import argparse,subprocess
from fitstyle24 import style
G=D/'react'
def makeboard(m):
    k=kitchen(initial(m,1))
    t=[str(k.w),str(len(m['grid'])),*(''.join(r).replace(' ','.')for r in m['grid']),str(int(k.ring))]
    pairs=[]
    for i in range(160):
        o=initial(m,1306926+i)
        a,b=[(p['position'][1]*k.w+p['position'][0])*4+p['direction']for p in o['players']]
        pairs.extend(((a,b),(b,a)))
    t+=[str(len(pairs)),*(f'{a} {b}'for a,b in pairs)]
    t.append(' '.join(str(k.pot_cost[g])for g in k.pots))
    for s in sorted(k.moves):
        t.append(' '.join(str(k.first.get(x,{}).get(s,-1)) for x in range(k.w*len(m['grid']))))
    return '\n'.join(t)
def bank(g):
    names={3:('cargo','olive','mango','pilot','early','rush','hold','steel'),4:('clerk','lilac','team','coop','moss','rose','birch','weave')}.get(g,())
    out=[str(len(names))]
    for name in names:
        a=localpeer(name);c=a.cfg
        assert c['nav']==('distance'if g==3 else'pose')
        out.append(' '.join(map(str,[*c['width'],c['temperature'],c['noise']])))
        for x in a.w:out.append(' '.join(map(str,np.ravel(x).tolist())))
    return '\n'.join(out)
def common(prefix,m,g):
    if g==5:
        with prefix.with_suffix('.nn').open('wb')as fd:
            for name in ('neural','drift','azure','sky','pine','sous'):
                a=localpeer(name)
                for x in a.weights:np.asarray(x,'<f4').tofile(fd)
                np.asarray([a.temperature,a.noise],'<f4').tofile(fd)
    if g==6:
        names=pgfiles(m)
        selected=[names[j%len(names)]for j in np.linspace(0,len(names)-1,8).round().astype(int)]
        with prefix.with_suffix('.pg').open('wb')as fd:
            np.asarray([len(selected)],'<i4').tofile(fd)
            for name in selected:
                with np.load(pgroot(name[2:])/f'rl{m}.npz',allow_pickle=False)as p:
                    for k in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):np.asarray(p[k],'<f4').tofile(fd)
def key_array(x):
    a,b,h,v,p,q,it=x[:,:7].astype('u8').T
    return (it<<34)|(a<<25)|(b<<16)|((h//2)<<13)|((v//2)<<10)|(p<<5)|q
def seed(folder,m,g):
    roots=[]
    for subset in folder:
        for p in sorted((D/'records'/subset).glob(f'{m}_*.npz')):
            name=p.stem.split('_',1)[1]
            label=style(name)
            if (g in (0,1,2,7,8)and label)or(g in (3,4,5,6)and label!=g-2):continue
            weight=1 if subset=='style' else 2
            if g in (0,1,2)and name==['balanced','delivery','patient'][g]:weight*=4
            roots.append((p,weight,name))
    assert roots,(m,g,folder)
    rows=[]
    for p,w,n in roots:
        with np.load(p)as f:z=f['z']
        x=z.reshape(-1,z.shape[-1]);x=x[x[:,7]<=3]
        keys,c=np.unique(key_array(x),return_counts=True)
        rows.append((keys,c*w))
    keys,c=map(np.concatenate,zip(*rows))
    keys,inverse=np.unique(keys,return_inverse=True)
    freq=np.bincount(inverse,c).astype('u4')
    ids=np.argsort(-freq.astype('i8'),kind='stable')
    result=np.empty(len(ids),dtype='u8,u4,u4')
    result['f0']=keys[ids];result['f1']=freq[ids];result['f2']=np.arange(len(ids))
    return result,[(p.relative_to(D).as_posix(),sha(p))for p,w,n in roots]
def launch(job):
    m,g,opts=job
    p=G/(opts.tag+f'_{m}_{g}')
    s=p.with_suffix('.json')
    if s.is_file() and not opts.force:
        f=read(s)
        if f['sha']==sha(p.with_suffix('.bin')):return f
    start=time.perf_counter()
    cap=opts.cap
    demo,ids=seed(opts.corpus,m,g)
    demo=demo[:cap//3];demo.tofile(p.with_suffix('.src'))
    common(p,m,g)
    benchmark={0:12,1:15.,4:13.,5:10.8,6:13.7,7:12.,9:10.5}
    base=benchmark[m] if g in (0,1,2,7,8) else benchmark[m]*.87 if g!=6 else benchmark[m]*.72
    desc='1\n'+makeboard(public()[m])+'\n'+bank(g)+'\n'
    args=[str(D/'steady24.exe'),str(p.relative_to(R)),g,cap,opts.shelves,base*opts.target,opts.gamma,opts.penalty,opts.mode,opts.extra,opts.phases,opts.horizon,opts.risk,opts.theta,opts.blend,opts.shrink,opts.idle,opts.sweeps]
    with p.with_suffix('.log').open('wb')as f:
        proc=subprocess.run(list(map(str,args)),input=desc.encode(),stdout=f,stderr=subprocess.PIPE,cwd=R)
    if proc.returncode:raise ValueError((p,proc.returncode,proc.stderr[-500:]))
    log=p.with_suffix('.log').read_text().splitlines()
    data=dict(m=m,group=g,config=vars(opts),training_input=ids,base=ANCHOR,source=sha(D/'steady24.cpp'),script=sha(D/'trainsteady24.py'),features=sha(D/'lib/peer19.h'),persist=sha(D/"persist24.h"),iteration=sha(D/"trust24.h"),end=sha(D/'deadline24.h'),seed_sha=sha(p.with_suffix('.src')),seconds=time.perf_counter()-start,log=log,sha=sha(p.with_suffix('.bin')))
    save(s,data)
    print(p.stem,round(data['seconds'],2),log[-4],log[-2],log[-1],flush=True)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--groups',nargs='+',type=int,default=[3,4,5,6,0,1,2])
    p.add_argument('--cap',type=int,default=700000);p.add_argument('--shelves',type=int,default=1)
    p.add_argument('--gamma',type=float,default=.992);p.add_argument('--penalty',type=float,default=.265)
    p.add_argument('--target',type=float,default=.95);p.add_argument('--extra',type=float,default=.003)
    p.add_argument('--mode',type=int,default=0);p.add_argument('--phases',type=int,default=4)
    p.add_argument('--corpus',nargs='+',default=['base','style']);p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--force',action='store_true')
    p.add_argument('--horizon',type=int,default=63);p.add_argument('--risk',type=float,default=0.)
    p.add_argument('--theta',type=float,default=.954);p.add_argument('--blend',type=float,default=.12)
    p.add_argument('--shrink',type=float,default=.7);p.add_argument('--idle',type=float,default=.0027)
    p.add_argument('--sweeps',type=int,default=6)
    args=p.parse_args()
    G.mkdir(exist_ok=True)
    jobs=[(m,g,args)for m in args.maps for g in args.groups]
    if args.jobs>1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(args.jobs)as workers:list(workers.map(launch,jobs))
    else:list(map(launch,jobs))

