"""Grow a robust, time-aware reply around productive state sequences under the transparent behavior model."""
from railsolve27 import *
def collect(m,a):
    orig,ids=rows(m,RULES);tables=[orig]
    path=rail/'opening'/f'm{m}.npz'
    with np.load(path)as z:
        assert str(z['sha'])==ANCHOR27
        tables.append(z['x'])
    ids.append((str(path.relative_to(ROOT)),sha(path)))
    options=defaultdict(list)
    styles=(0,2)if a.kind==4 else (0,1,2)if a.kind>=3 else (a.kind,)
    for file in (rail/'routes').glob(f'{m}-*.json'):
        mm,g,var,sp,r,side,width,item,flags,dur=map(int,file.stem.split('-'))
        if g not in styles or side!=a.side:continue
        b=read(file)
        if b['unmatched']:continue
        rate=(b['orders']-1)*.71+b['orders']*400/max(b['t'],40)
        if r!=a.role:rate-=.11
        options[g].append((-rate,file.as_posix(),b))
    for g,family in sorted(options.items()):
        picks=sorted(family)[:a.keep]
        best=picks[0][2]['orders']
        print('family',g,len(picks),best,picks[0][2]['t'],flush=True)
        for order,(_,name,b)in enumerate(picks):
            if b['orders']<best-1:continue
            p=Path(name).with_suffix('.demo')
            assert sha(p)==b['demo']
            d=np.fromfile(p,dtype=orig.dtype)
            assert len(d)==b['t']
            weight=10 if order<3 else 3 if order<8 else 1
            d['f2']=[10*weight+int(a)for a in b['path'][::2]]
            ids.append((p.relative_to(ROOT).as_posix(),sha(p)))
            tables.append(d)
    assert len(tables)>2
    return np.concatenate(tables),ids
def build(a):
    m=a.m
    root=rail/a.out;root.mkdir(exist_ok=True)
    p=root/f'm{m}'
    limit=a.cap;guard(a.guard+int(a.cap/3300))
    inp,ids=collect(m,a)
    scale=[12,15,15,20,13.5,10.8,13.8,12.,8.9,10.5][m]
    prefix=str(p.relative_to(ROOT))
    args=['build/rail/distill27.exe',prefix,limit,a.kind,a.items,a.flags,a.gamma,a.fine,scale*a.rate,a.beam,a.width,a.duration,a.depth,a.phases,a.role,a.trials,a.side,0]
    code={f.name:sha(f)for f in [Path(__file__),rail/'distill27.cpp',rail/'distill27.exe',D/'rail/counter24.cpp',D/'rail/search.cpp']}
    sig=dict(cmd=args,core=code,inputs=ids,board=hashlib.sha256(board(m)).hexdigest(),baseline=ANCHOR27)
    summary=p.with_suffix('.json')
    if summary.exists():
        result=read(summary)
        assert result['setup']==json.loads(json.dumps(sig))and result['digest']==sha(p.with_suffix('.npz'))
        return
    inp.tofile(p.with_suffix('.init'))
    with p.with_suffix('.log').open('wb')as log:
        subprocess.run(list(map(str,args)),cwd=ROOT,check=True,input=board(m),stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(p.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1])
    assert (raw['f1']>=0).all() and (raw['f1']<=5).all()
    np.savez_compressed(p.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=p.with_suffix('.log').read_text().splitlines()
    save(summary,dict(setup=sig,digest=sha(p.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.out,m,' '.join(lines[-4:]),flush=True)
if __name__=='__main__':
    from collections import defaultdict
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('m',type=int)
    for k,d in dict(cap=2050000,kind=3,items=2,flags=3,gamma=.996,fine=.34,rate=.91,beam=1,width=510,duration=400,depth=164,phases=5,role=0,trials=114000,guard=4530,side=0,keep=20).items():
        p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args();build(a)
