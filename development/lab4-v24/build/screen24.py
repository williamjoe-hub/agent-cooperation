"""Counterfactual development trials or end-to-end predicted-style runs, evaluated separately."""
from arena24 import *
import sense24,respond24 as ctrl
from fitstyle24 import style
from trainreact24 import G
def ask(e,obs):
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
    r=e.sense24;r.update(e.k,encode(e.k,obs),e.role)
    if e.active:a=baseact(e,obs)
    else:
        g=truth if mode=='oracle' else ctrl.select(r,int(mode[1:])) if mode.startswith('s')else int(mode)
        a=ctrl.choose(e,obs,baseact,books,g)
    return r.sent(a)
def getbook(m,g,tag):
    p=G/f'{tag}_{m}_{g}.bin'
    assert sha(p)==read(p.with_suffix('.json'))['sha']
    a=np.fromfile(p,'u8,u4,u4')
    return (np.ascontiguousarray(a['f0']),a['f1'].astype('u1'))
def runmap(cfg):
    global bank,mode,truth,books
    m,c=cfg
    bank=sense24.load(D/(c.net+'.npz'))
    books={g:getbook(m,g,c.tag) for g in c.groups}
    Episode.act=ask
    for name in (c.people if c.people else sum(table(m).values(),[])):
        g=style(name);truth=7 if not g else g+2
        if truth not in books or c.limit and truth!=c.limit:continue
        ref=D/'records'/c.base/f'{m}_{name}.json'
        if not ref.is_file():continue
        raw=read(ref)
        for mode in c.modes:
            f=D/'bench'/c.out/f'{m}_{name}_{mode}.json'
            if f.exists()and not c.force:continue
            n=c.n or raw['n'];data,rec=bench(m,name,n,raw['seed'],True)
            a=np.array(raw['orders'])[:,:n];b=np.array(data['orders'])
            assert b.shape==a.shape
            diff=int((b-a).sum())
            qty=rec[:,:,-1,-1].tolist()
            save(f,dict(ref=a.tolist(),who=truth,mode=mode,tag=c.tag,n=n,m=m,name=name,orders=b.tolist(),delta=diff,matched=qty,seconds=data['time'],base=ANCHOR,sense=sha(D/(c.net+'.npz')),policy=sha(D/'respond24.py')))
            print(m,name,mode,'gain',diff,'counts',a.sum(),b.sum(),'hits',round(np.mean(qty),1),'sec',round(sum(data['time']),2),flush=True)
def report(out):
    from collections import defaultdict
    d=defaultdict(list)
    for p in sorted((D/'bench'/out).glob('*.json')):
        v=read(p)
        a,b=np.array(v['ref']),np.array(v['orders'])
        d[(v['mode'],v['m'],v['who'])].append(np.array([a,b]).reshape(2,-1))
    for k,a in sorted(d.items()):
        x,y=np.hstack(a)
        print(*k,'n',len(x),x.sum(),y.sum(),round(float((y-x).mean()),4),'zeros',sum(x==0),sum(y==0))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('out');p.add_argument('maps',type=int,nargs='*')
    p.add_argument('--groups',type=int,nargs='+',default=[3,4,5,6,7]);p.add_argument('--base',default='base')
    p.add_argument('--modes',nargs='+',default=['oracle'])
    p.add_argument('--n',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--net',default='sense24')
    p.add_argument('--people',nargs='+');p.add_argument('--force',action='store_true');p.add_argument('--limit',type=int)
    c=p.parse_args()
    if c.maps:
        tasks=[(m,c)for m in c.maps]
        if c.workers==1:list(map(runmap,tasks))
        else:
            with ProcessPoolExecutor(c.workers)as pool:list(pool.map(runmap,tasks))
    report(c.out)

