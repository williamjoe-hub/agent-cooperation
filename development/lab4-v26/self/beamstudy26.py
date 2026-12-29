from stock25 import choices
from lean26 import *
from exchange26 import proposals
from wave26 import collection
def settings(k):
    ex=proposals(k)
    d=collection(k)
    p=choices(k)
    first={h:[c for _,c,v,*_ in p if v==h] for h in range(1,4)}
    def pick(*options):
        res={}
        for q in options:
            if isinstance(q,str):q=ex.get(q,d.get(q))
            for c,h in q:
                res[c]=res.get(c,0)|h
        return tuple(sorted(res.items()))
    def prior(h,i=0):
        return [(first[h][i],1<<h)] if len(first[h])>i else []
    return dict(
        burn=pick('reacho','reachp','reachs'),
        counter=pick('pair_ops','buffer_ops'),
        side=pick('turn_ops','buffer_os',prior(1),prior(3)),
        simple=pick('pair_os','reachp'),
        tray=pick('oos',prior(2),prior(3,1)),
        hybrid=pick('pair_os','turn_ops',prior(1),prior(3)),
        warm=pick('reacho','buffer_os','turn_ops'),
        reach=pick('reacho','reachp'),
        serve=pick('buffer_ret','reachp'),
    )
def probe(j,label,k,row,a,entry,ticks,cap,beta,orient):
    power()
    load=row['new']['score']
    layout=shelves(pretty(k,entry));info=move_book(k,layout)
    if len(info[0])>64 or len(entry)>8:return dict(error='pose')
    queries,refs,real,order=states(k,row,a,ticks,info)
    name=str(WORK/'study'/f'beam_{os.getpid()}')
    cb=directed(k,entry,orient) if orient>=0 else None
    write_problem(name+'.in',k,layout,queries,food=2,dishes=2,early=23,lag=0,limit=3,orientation=cb)
    expect=beta*400/(sum(load)/16+0.55)
    args=[str(OLD/'beam25.exe'),name+'.in',name+'.out',str(cap),str(max(load)+3),'0',str(expect),'1.0','1.0','0']
    with open(name+'.log','w') as f:
        r=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    log=Path(name+'.log').read_text().splitlines()
    if r.returncode:return dict(error=log[-1])
    results=outputs(name);delta={t:[0]*16 for t in ticks}
    assert len(results)==len(queries)
    for u,((v,t),z,n,(w,q,d,opp,path)) in enumerate(zip(refs,real,order,results)):
        if w+n<=load[v]:continue
        got=n
        for act in path:z,o=step(k,z,*act);got+=o
        assert got==w+n and t+d<=400
        delta[t][v]=got-load[v]
    return dict(delta=delta,label=label,j=j,geom=pretty(k,entry),cap=cap,beta=expect)
def study(name,cap,beta,orient,lo,hi,options):
    path=WORK/(name+'.json')
    q=json.loads(path.read_text()) if path.is_file() else {}
    for j in range(lo,hi):
        if j%5==4:continue
        power()
        k,row,spec,a=family(j)
        g=settings(k)
        for key in options or g:
            v=f'{j}_{key}'
            if v in q:continue
            r=probe(j,key,k,row,a,g[key],(10,12,16,21,30,38,44),cap,beta,orient)
            q[v]=r
            if 'delta'in r:
                if sum(r['delta'][12]):print(j,key,r['geom'],[sum(x)for x in r['delta'].values()],flush=True)
            else:print(v,r,flush=True)
        path.write_text(json.dumps(q))
if __name__=='__main__':
    name,cap,beta,orient,lo,hi,*options=sys.argv[1:]
    study(name,int(cap),float(beta),int(orient),int(lo),int(hi),options)


