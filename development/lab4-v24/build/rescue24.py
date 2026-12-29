"""Counterfactual development trials or end-to-end predicted-style runs, evaluated separately."""
from arena24 import *
import sense24,respond24 as ctrl
from fitstyle24 import style
from trainreact24 import G
import decide24 as rt
import detour24
def ask(e,obs):
    if not hasattr(e,'rescue24'):
        e.rescue24=detour24.Watch()
    d=e.rescue24
    z=encode(e.k,obs)
    d.update(e.k,z,e.role)
    if mode.startswith('d'):
        if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
        s=e.sense24;s.update(e.k,z,e.role);g=-1
    else:
        s,r=rt.observe(e,obs,bank)
        g=r.estimate(s,0)
    if e.active:a=baseact(e,obs)
    else:
        code=int(mode[1:]);a=None
        if d.trigger(e.k,z,e.role,s,code,g):
            a=d.act(e.k,z,e.role,code,obs['remaining'])
            if a is not None:a=rt.commit(e,a)
        else:d.plan.clear()
        if a is None:
            if g<0:a=baseact(e,obs)
            else:a=rt.strategy(e,obs,baseact,board,books,g,True)
    d.last=a
    return s.sent(a)
def getbook(m,g,tag):
    p=G/f'{tag}_{m}_{g}.bin'
    assert sha(p)==read(p.with_suffix('.json'))['sha']
    a=np.fromfile(p,'u8,u4,u4')
    return (np.ascontiguousarray(a['f0']),a['f1'].astype('u1'),4 if read(p.with_suffix('.json'))['config']['mode']&8 else g)
def runmap(cfg):
    global bank,mode,truth,books,board
    m,c=cfg;board=m
    bank=sense24.load(D/(c.net+'.npz'))
    books={}
    for g in c.groups:
        prefix=c.tag
        if all(v.startswith('d')for v in c.modes):continue
        if c.mix:
            prefix=read(D/(c.mix+'.json')).get(str(m),{}).get(str(g))
            if prefix is None:continue
        books[g]=getbook(m,g,prefix)
    Episode.act=ask
    for name in (c.people if c.people else sum(table(m).values(),[])):
        g=style(name);truth=7 if not g else g+2
        if c.limit and truth!=c.limit or truth not in books and not c.every and not c.limit:continue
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
            save(f,dict(ref=a.tolist(),who=truth,mode=mode,tag=c.tag,n=n,m=m,name=name,orders=b.tolist(),delta=diff,matched=qty,seconds=data['time'],base=ANCHOR,sense=sha(D/(c.net+'.npz')),policy=sha(D/'detour24.py'),tracker=sha(D/'tracker24.py'),mix=c.mix))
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
    p.add_argument('--modes',nargs='+',default=['d3'])
    p.add_argument('--n',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--net',default='sense24')
    p.add_argument('--people',nargs='+');p.add_argument('--force',action='store_true');p.add_argument('--limit',type=int)
    p.add_argument('--mix');p.add_argument('--every',action='store_true')
    c=p.parse_args()
    if c.maps:
        tasks=[(m,c)for m in c.maps]
        if c.workers==1:list(map(runmap,tasks))
        else:
            with ProcessPoolExecutor(c.workers)as pool:list(pool.map(runmap,tasks))
    report(c.out)

