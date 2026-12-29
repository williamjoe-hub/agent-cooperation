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
def common(prefix,m,g,opts):
    sys.path.insert(0,str(D/'active'))
    from learn24 import pgnumbers,pgfile
    assert g==6
    names=[f'scratch-{s}-{e}'for s in (0,1)for e in (40,64,80,96)]
    if opts.blend=='fresh':names+=['scratch-0-32','scratch-1-32']
    if opts.blend=='late':names=[n for n in names if not n.endswith('40')]
    if opts.blend=='both':names+=pgfiles(m)[-6:]
    if opts.blend=='only':names=[n for n in names if n.startswith(f'scratch-{opts.family}-')]
    if opts.blend=='wide':names=[f'wide-3-{e}' for e in (64,96,128,160,176,200)]+names[1::2]
    if opts.blend=='old':names=pgfiles(m)[-9:]
    if opts.blend=='waiter':
        names=[f'wide-3-{e}'for e in (80,112,144,176,200)]+['scratch-1-88','scratch-1-96']
    if opts.blend=='chef':
        names=[f'scratch-0-{e}'for e in (32,48,64,80,96)]+['scratch-1-40','scratch-1-64']
    if opts.blend=='general':
        names=[f'wide-3-{e}'for e in (40,88,128,176,200)]+[f'scratch-{v}-{e}'for v in (0,1)for e in (48,80,96)]
    if opts.blend=='baseline_mixed':
        names=pgfiles(m)[-8:]+[f'wide-3-{e}'for e in (88,160,200)]+['scratch-0-64','scratch-1-96']

    roles=[f'{r}-0-{e}' for r in ('serve','supply')for e in (64,112,144,168)]
    extras=[f'wide-3-{e}'for e in (72,136,184,200)]
    if opts.blend=='club':
        names=roles+extras+['scratch-0-80','scratch-1-96']
    if opts.blend=='catch':
        names=roles[:4]+extras+['scratch-1-88','scratch-1-96']
    if opts.blend=='set':
        names=roles[4:]+['scratch-0-56','scratch-0-80','scratch-1-80','wide-3-144']
    if opts.blend=='cancel':
        names=['pg24_11','pg24_12','pg24_13','pg24_14','pg24_15']+pgfiles(m)[:6]
    if opts.blend=='blend':
        names=['pg24_11','pg24_12','pg24_13','pg24_14']+pgfiles(m)[:3]+extras[::2]+roles[::2]+['scratch-1-80']

    with prefix.with_suffix('.pg').open('wb')as fd:
        np.asarray([len(names)],'<i4').tofile(fd)
        for name in names:
            for x in pgnumbers(m,name):np.asarray(x,'<f4').tofile(fd)
    return {name:sha(pgfile(m,name))for name in names}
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
    from frontier24 import guard
    guard(2360)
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
    teachers=common(p,m,g,opts)
    benchmark={0:12,1:15.,4:13.,5:10.8,6:13.7,7:12.,9:10.5}
    base=benchmark[m] if g in (0,1,2,7,8) else benchmark[m]*.87 if g!=6 else benchmark[m]*.72
    desc='1\n'+makeboard(public()[m])+'\n'+bank(g)+'\n'
    args=[str(D/'crew24.exe'),str(p.relative_to(R)),g,cap,opts.shelves,base*opts.target,opts.gamma,opts.penalty,opts.mode,opts.extra,opts.phases,opts.horizon,opts.risk]
    with p.with_suffix('.log').open('wb')as f:
        proc=subprocess.run(list(map(str,args)),input=desc.encode(),stdout=f,stderr=subprocess.PIPE,cwd=R)
    if proc.returncode:raise ValueError((p,proc.returncode,proc.stderr[-500:]))
    log=p.with_suffix('.log').read_text().splitlines()
    data=dict(m=m,group=g,coding=10,teachers=teachers,config=vars(opts),training_input=ids,base=ANCHOR,source=sha(D/'crew24.cpp'),script=sha(D/'trainclub24.py'),features=sha(D/'lib/counter24.h'),end=sha(D/'deadline24.h'),seed_sha=sha(p.with_suffix('.src')),seconds=time.perf_counter()-start,log=log,sha=sha(p.with_suffix('.bin')))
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
    p.add_argument('--blend',default='fresh');p.add_argument('--family',type=int,default=0)
    args=p.parse_args()
    G.mkdir(exist_ok=True)
    jobs=[(m,g,args)for m in args.maps for g in args.groups]
    if args.jobs>1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(args.jobs)as workers:list(workers.map(launch,jobs))
    else:list(map(launch,jobs))

