"""Counterfactual development trials or end-to-end predicted-style runs, evaluated separately."""
from arena24 import *
import sense24,respond24 as ctrl
from fitstyle24 import style
from trainreact24 import G
import decide24 as rt
import panelbench24 as pb,pilot24 as sm,identify24 as cl
def ask(e,obs):
    s,r=rt.observe(e,obs,bank)
    if e.active:return s.sent(baseact(e,obs))
    num=int(mode[1:]) if mode.startswith('d')else 0
    g=truth if mode=='label' else sm.recommend(e,e.k,board,model,num)
    if mode=='label' and r.t<14:return s.sent(baseact(e,obs))
    if any(h==9 for _,h in s.previous[5]) and rt.decision(e,s.previous,6,books,obs['remaining']) is None:
        import tray24
        u=tray24.choose(e,obs)
        if u is not None:return s.sent(u)
    a=sm.react(e,obs,baseact,books,g,board,num)
    return s.sent(a)
def getbook(m,g,tag):
    p=G/f'{tag}_{m}_{g}.bin'
    assert sha(p)==read(p.with_suffix('.json'))['sha']
    a=np.fromfile(p,'u8,u4,u4')
    return (np.ascontiguousarray(a['f0']),a['f1'].astype('u1'),read(p.with_suffix('.json')).get('coding',g))
def runmap(cfg):
    global bank,mode,truth,books,board,model
    m,c=cfg;board=m
    bank=sense24.load(D/(c.net+'.npz'))
    model=cl.read(D/'identify24.npz')
    books={}
    for g in c.groups:
        prefix=c.tag
        if c.mix:
            prefix=read(D/(c.mix+'.json')).get(str(m),{}).get(str(g))
            if prefix is None:continue
        books[g]=getbook(m,g,prefix)
    Episode.act=ask
    for name in (c.people if c.people else sum((pb.deck(m)if c.base=='outside' else table(m)).values(),[])):
        g=style(name);truth=pb.classes(name) if c.base=='outside' else (7 if not g else g+2)
        if c.limit and truth!=c.limit or truth not in books and not c.every:continue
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
            save(f,dict(ref=a.tolist(),who=truth,mode=mode,tag=c.tag,n=n,m=m,name=name,orders=b.tolist(),delta=diff,matched=qty,seconds=data['time'],base=ANCHOR,sense=sha(D/(c.net+'.npz')),policy=sha(D/'pilot24.py'),tracker=sha(D/'tracker24.py'),mix=c.mix))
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
    p.add_argument('--modes',nargs='+',default=['d0'])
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

