"""Compare geometry-only shelf options at fixed V24-R development continuations."""
from oracle25 import *
from stock25 import selections
def pretty(k,setting):
    return ','.join(code(c,''.join('ops'[h-1]for h in (1,2,3)if mask&(1<<h)),k)for c,mask in setting)

def test(j,method,setting,k,row,b,config=(3,2,23,0,4),cap=580000,ticks=(0,12,20,27,35,45,55)):
    start=time.perf_counter()
    score=row['new']['score']
    layout=shelves(pretty(k,setting))
    info=move_book(k,layout)
    queries,refs,real,order=states(k,row,b,ticks,info)
    folder=WORK/'study';folder.mkdir(exist_ok=True)
    name=str(folder/'select')
    if len(info[0])>64:return dict(error='poses')
    food,dishes,early,lag,maximum=config
    write_problem(name+'.in',k,layout,queries,food=food,dishes=dishes,early=early,lag=lag,limit=maximum)
    args=[str(WORK/'solve25.exe'),name+'.in',name+'.out',str(cap),str(max(score)+4),'0']
    power()
    with open(name+'.log','w') as f:
        result=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    geom=pretty(k,setting)
    log=Path(name+'.log').read_text().splitlines()
    meta=dict(j=j,method=method,geom=geom,time=round(time.perf_counter()-start,3))
    if result.returncode:
        return {**meta,'error':log[-1]}
    rows=outputs(name)
    assert len(rows)==len(queries)
    delta={t:[0]*16 for t in ticks}
    for i,((v,t),z,orders,(n,w,d,opp,p)) in enumerate(zip(refs,real,order,rows)):
        if n+orders>score[v]:
            assert d<=400-t and len(p)==d
            actual=orders
            for x,y in p:z,r=step(k,z,x,y);actual+=r
            assert actual==n+orders
            delta[t][v]=actual-score[v]
    count,edges=next((int(line.split()[1]),int(line.split()[3]))for line in log if line.startswith('done '))
    if sum(delta[0])>0 or sum(delta[27])>0:
        print(j,method,geom,'delta',[sum(x) for t,x in delta.items()],'nodes',count,'elapsed',meta['time'],flush=True)
    return {**meta,'delta':delta,'states':count,'edges':edges}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=25)
    parser.add_argument('--cap',type=int,default=580000)
    parser.add_argument('--which',default='')
    parser.add_argument('--tags',default='')
    parser.add_argument('--cfg',default='3,2,23,0,4')
    a=parser.parse_args()
    dst=WORK/(a.name+'.json')
    meta=json.loads(dst.read_text())if dst.exists()else {}
    chosen=list(map(int,a.which.split(',')))if a.which else range(a.start,a.stop)
    for j in chosen:
        if j%5==4:continue
        power()
        k,row,spec,p,b=development(j)
        for method,setting in selections(k).items():
            tag=f'{j}_{method}'
            if a.tags and method not in a.tags.split(','):continue
            if tag in meta:continue
            power()
            r=test(j,method,setting,k,row,b,tuple(map(int,a.cfg.split(','))),a.cap)
            meta[tag]=r
            dst.write_text(json.dumps(meta))
        print('finished',j,'memory',mem(),flush=True)

