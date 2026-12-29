from lab24 import *
from trainclub24 import makeboard
from frontier24 import guard
from learn24 import pgnumbers,pgfile
import subprocess,argparse
def names(m):
    tr=[f'pg24_{i}'for i in range(11,16)]+pgfiles(m)[:14]
    other=[f'scratch-{s}-{e}'for s in (0,1) for e in (32,64,96)]+[f'wide-3-{e}'for e in (64,120,168,200)]+[f'{role}-0-{e}'for role in ('serve','supply')for e in (80,128,168)]
    alt=[f'pg24_{i}'for i in (1,2,16,17)]+[f'scratch-2-{e}'for e in (32,64,96)]+[f'wide-4-{e}'for e in (104,152,200)]+[f'{role}-1-{e}'for role in ('serve','supply')for e in (80,128,168)]
    return tr+other,alt
def bank(path,m,people):
    with path.open('wb')as fd:
        np.asarray([len(people)],'<i4').tofile(fd)
        for name in people:
            for x in pgnumbers(m,name):np.asarray(x,'<f4').tofile(fd)
def visit(m,n,labels):
    guard(2250)
    root=D/'study'/str(m)
    root.mkdir(exist_ok=True,parents=True)
    tr,dev=names(m);names0=tr+dev
    assert len(names0)<=64 and len(set(names0))==len(names0)
    labels=list(dict.fromkeys(labels))
    tables=[(x,D/'react'/f'{x}_{m}_6.bin')for x in labels]
    model={v:sha(pgfile(m,v))for v in names0}
    cfg=dict(train=tr,dev=dev,weights=model,sim=sha(D/'study24.cpp'),games=n,seed=5778319,code=sha(__file__))
    pars=[(x,p)for x,p in tables if p.exists()and p.with_suffix('.json').exists() and not (root/f'{x}_{n}.json').exists()]
    if not pars:return
    people=root/f'bank_{os.getpid()}.pg'
    bank(people,m,names0)
    command=[str(D/'study24.exe'),n,cfg['seed'],people.relative_to(R)]
    for x,p in pars:
        meta=read(p.with_suffix('.json'));assert sha(p)==meta['sha']
        command.extend([p.relative_to(R),meta.get('coding',4 if meta['config']['mode']&8 else 6)])
    try:
        tic=time.perf_counter()
        c=subprocess.run(list(map(str,command)),input=('1\n'+makeboard(public()[m])+'\n').encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=R)
        if c.returncode:raise RuntimeError((c.returncode,c.stderr[-460:]))
        r=np.fromstring(c.stdout.decode(),dtype='i',sep=' ').reshape(len(pars),len(names0),24)
        for j,((name,p),a)in enumerate(zip(pars,r)):
            assert (a[:,0]==j).all()and(a[:,1]==np.arange(len(names0))).all()
            save(root/f'{name}_{n}.json',dict(**cfg,table=sha(p),tag=name,m=m,values=a[:,2:].tolist()))
            t=a[:,2:]/n
            print(m,name,len(t),*[(round(float(ss[:,0].mean()),2),round(float(ss[:,2].mean()),2))for ss in (t[:len(tr)],t[len(tr):])],'elapsed',round(time.perf_counter()-tic,2),flush=True)
    finally:
        people.unlink(missing_ok=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('maps',nargs='+',type=int);q.add_argument('--n',type=int,default=18)
    q.add_argument('--labels',nargs='+',default='t1 v0 cancel pg1 club catch join waiter chef native stick latent'.split())
    c=q.parse_args()
    for i in c.maps:visit(i,c.n,c.labels)
