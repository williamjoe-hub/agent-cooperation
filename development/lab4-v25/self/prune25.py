"""Estimate room for improvement on *development only* maps.

Exhaustive optimization with no counters or a small set of local counters.
Optional sampled larger graph. Every reported continuation is simulated.
"""
from verify25 import *
from cadence24 import market, rate
from collections import Counter, defaultdict
import subprocess

def development(j):
    assert 0<=j<600
    generate=generator()
    row=json.loads((WORK/'chef25_dev.json').read_text())['cases'][str(j)]
    spec=generate(row['f'],row['m'])
    assert 22000000<=row['m']<22900000
    k=kitchen(initial(spec,row['seeds'][0]))
    with np.load(WORK/'dev'/f'{j}.npz')as paths:a=paths['a'].copy();b=paths['b'].copy()
    return k,row,spec,a,b

def code(c,h,k):
    return f'{c%k.w}{c//k.w}{h}'
def arm_list(k,row,paths):
    used=Counter()
    for z,column in zip(row['initial'],paths.T.tolist()):
        z=tuplez(z)
        for t,ab in enumerate(column):
            z,r=step(k,z,*divmod(ab,6))
            if 5 in divmod(ab,6):
                used.update((c,'ops'[H[h]-1])for c,h in z[5])
    return used

def options(k,used):
    seen={}
    for h,src,dst in [('o',k.onions,k.pots),('p',k.plates,k.pots),('s',k.pots,k.goals)]:
        for v in src:
            for w in dst:
                for c in k.counters:
                    f=[s for s,d in k.dist[c].items()if d==1]
                    for x in f:
                        for y in f:
                            l=k.dist[v][x];r=k.dist[w][y]
                            d=l+r-k.link[v,w]
                            local=x==y
                            p=l if h=='s' else r
                            metric=d+0.16*abs(l-r)+0.28*p+1*local-0.85*(h=='o')
                            metric-=min(5,used[c,h]/24)
                            key=c,h
                            seen[key]=min(seen.get(key,(999,)),(metric,c,h,x,y))
    return sorted(seen.values())

def select(k,used,method):
    candidates=options(k,used)
    result={}
    if method=='direct':return []
    elif method=='known':items=list(dict.fromkeys([x for x,n in used.most_common()]+[(c,h)for v,c,h,x,y in candidates]))[:2]
    elif method[0]=='k':
        n=int(method[1:]);items=[(c,h)for v,c,h,x,y in candidates[:n]]
    elif method[0] in 'ops':
        incumbent=list(used.most_common(1))
        items=[x for x,n in incumbent]
        for h in method:
            x=next((c,g)for v,c,g,x,y in candidates if g==h and (c,h)not in items)
            items.append(x)
    elif method=='wide':
        items=[(c,h)for v,c,h,x,y in candidates if x!=y and v<3.5][:6]
        items+=[(c,h)for v,c,h,x,y in candidates if x==y][:4]
    else:raise ValueError(method)
    for c,h in items:
        old=result.get(c,'')
        if h in old:continue
        result[c]=old+h
        grid=[((p%k.w,p//k.w),s) for p,s in result.items()]
        info=move_book(k,grid)
        if len(info[0])>64 or len(info[1])>40:
            if old:result[c]=old
            else:del result[c]
    return [((p%k.w,p//k.w),s)for p,s in result.items()]

def states(k,row,a,ticks,info):
    queries=[];refs=[];real=[];order=[]
    for v,z in enumerate(row['initial']):
        z=tuplez(z);count=0
        for t in range(max(ticks)+1):
            if t in ticks:
                key=descriptor(z,info,k)
                if key is not None:
                    target=row['new']['score'][v]-count+1
                    queries.append(key+(400-t,target));refs.append((v,t));real.append(z);order.append(count)
            z,d=step(k,z,*divmod(int(a[t,v]),6))
            count+=d
    return queries,refs,real,order

def oracle(j,method='known',solver='solve25',cap=1700000,ticks=(0,8,12,20,27,32),save=False):
    start=time.perf_counter()
    k,row,spec,a,b=development(j)
    if k.bridge:return dict(skip=True)
    score=row['new']['score']
    used=arm_list(k,row,b)
    layout=select(k,used,method)
    info=move_book(k,layout)
    queries,refs,real,order=states(k,row,b,ticks,info)
    folder=WORK/'study';folder.mkdir(exist_ok=True)
    prefix=folder/f'pr_{method}_{j}_{solver}'
    name=str(prefix)
    write_problem(name+'.in',k,layout,queries,food=cfg[0],dishes=cfg[1],early=cfg[2],lag=cfg[3],limit=cfg[4])
    extra=[]
    if solver.startswith('beam'):
        beta=0.70*(400/(sum(score)/16))+0.30*rate(k)
        extra=[str(beta)]
    args=[str(WORK/(solver+'.exe')),name+'.in',name+'.out',str(cap),str(max(score)+4),'1',*extra]
    power()
    with open(name+'.log','w') as f:
        result=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    geom=','.join(str(x)+str(y)+s for (x,y),s in layout)
    log=Path(name+'.log').read_text().splitlines()
    meta=dict(j=j,method=method,score=score,base=row['base']['score'],geom=geom,time=round(time.perf_counter()-start,3),used=[(code(c,h,k),int(n)) for (c,h),n in used.most_common()])
    if result.returncode:
        print('skip',j,method,geom,log[-1],flush=True)
        return {**meta,'error':log[-1]}
    rows=outputs(name)
    assert len(rows)==len(queries)
    times={t:[None]*16 for t in ticks}
    delta={t:[0]*16 for t in ticks}
    for i,((v,t),z,orders,(n,w,d,opp,p)) in enumerate(zip(refs,real,order,rows)):
        times[t][v]=d+t
        if n+orders>score[v]:
            assert d<=400-t and len(p)==d
            actual=orders
            for x,y in p:z,r=step(k,z,x,y);actual+=r
            assert actual==n+orders
            delta[t][v]=actual-score[v]
    count=next(int(line.split()[1])for line in log if line.startswith('done '))
    print(j,method,geom,'old',sum(score)/16,'delta',[(t,sum(x)) for t,x in delta.items()],'best',min(times[ticks[0]]),'nodes',count,'elapsed',meta['time'],flush=True)
    if save:
        Path(name+'.json').write_text(json.dumps(dict(j=j,queries=queries,refs=refs,real=real,order=order)))
    return {**meta,'delta':delta,'time_finish':times,'states':count}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--methods',default='direct,known')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=35)
    parser.add_argument('--cap',type=int,default=1500000)
    parser.add_argument('--which',default='')
    parser.add_argument('--solver',default='solve25')
    parser.add_argument('--params',default="3,2,23,50,4")
    a=parser.parse_args()
    cfg=tuple(map(int,a.params.split(',')))
    dst=WORK/(a.name+'.json')
    meta=json.loads(dst.read_text())if dst.exists()else {}
    chosen=list(map(int,a.which.split(',')))if a.which else range(a.start,a.stop)
    for j in chosen:
        for method in a.methods.split(','):
            tag=f'{j}_{method}'
            if tag in meta:continue
            power()
            r=oracle(j,method,a.solver,a.cap,save=True)
            meta[tag]=r
            dst.write_text(json.dumps(meta,indent=1))


