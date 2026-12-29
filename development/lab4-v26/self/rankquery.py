"""Measure sparse station graphs with oriented counters and independent item budgets."""
from thin26 import *

def directed(k,setting,dist,scale=0.22):
    use={}
    for v,mask in setting:
        faces=[s for s,d in k.dist[v].items()if d==1]
        incoming={};outgoing={}
        for h in (1,2,3):
            if not mask&(17<<h):continue
            p=(None,k.onions,k.plates,k.pots)[h]
            q=(None,k.pots,k.pots,k.goals)[h]
            for a in p:
                for b in q:
                    m=min(k.dist[a][s]for s in faces)
                    n=min(k.dist[b][s]for s in faces)
                    for s in faces:
                        if k.dist[a][s]<=m+dist:incoming[s]=incoming.get(s,0)|(1<<h)
                        if k.dist[b][s]<=n+dist:outgoing[s]=outgoing.get(s,0)|(1<<h)
        for s in faces:use[s]=(incoming.get(s,0),outgoing.get(s,0))
    return lambda k,s,p,m: use[s]

def query(j,tag,setting,k,row,a,config,cap=1450000,ticks=(0,12,20,36,42,48,54,60,72),write=False):
    start=time.perf_counter()
    score=row['new']['score']
    layout=shelves(pretty(k,setting));info=move_book(k,layout)
    if len(info[0])>64:return dict(j=j,method=tag,error='poses')
    queries,refs,real,order=states(k,row,a,ticks,info)
    folder=WORK/'study'
    name=str(folder/f'short_{os.getpid()}')
    food,dishes,early,lag,maximum,dist,gap=config
    cb=directed(k,setting,dist)if dist>=0 else None
    write_problem(name+'.in',k,layout,queries,food=food,dishes=dishes,early=early,lag=lag,limit=maximum,orientation=cb)
    args=[str(OLD/'beam25.exe'),name+'.in',name+'.out',str(cap),str(max(score)+4),'0',str(gap), '0.74','0.68']
    power()
    with open(name+'.log','w') as f:
        result=subprocess.run(args,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,stderr=f)
    log=Path(name+'.log').read_text().splitlines()
    meta=dict(j=j,method=tag,geom=pretty(k,setting),time=round(time.perf_counter()-start,3))
    if result.returncode:return {**meta,'error':log[-1]}
    rows=outputs(name)
    assert len(rows)==len(queries)
    delta={t:[0]*16 for t in ticks}
    records=[]
    for i,((v,t),z,orders,(n,w,d,opp,p)) in enumerate(zip(refs,real,order,rows)):
        if n+orders>score[v]:
            assert d<=400-t and len(p)==d
            actual=orders;trace=[];last=z
            for u,(x,y) in enumerate(p):
                if write and 5 in (x,y):
                    for h,b in enumerate((x,y)):
                        if b!=5:continue
                        s=z[h];c=s//4+(-k.w,k.w,1,-1)[s%4]
                        trace.append((u+t+1,h,c,z[2+h],s))
                z,r=step(k,z,x,y);actual+=r
            assert actual==n+orders
            delta[t][v]=actual-score[v]
            if write:records.append(dict(v=v,t=t,finish=t+d,trace=trace))
    count,edges=next((int(line.split()[1]),int(line.split()[3]))for line in log if line.startswith('done '))
    if sum(delta[ticks[0]])>0 or sum(delta[ticks[1]])>0 or write:
        print(j,tag,meta['geom'],'delta',[sum(x) for t,x in delta.items()],'nodes',count,'elapsed',meta['time'],flush=True)
    if write:(WORK/'study'/f'{j}_{tag}.json').write_text(json.dumps(records))
    return {**meta,'delta':delta,'states':count,'edges':edges}

MODES={
 'orient':(3,2,23,0,3,0,60),
 'dual':(2,2,23,0,2,0,60),
 'soft':(2,2,23,0,2,1,60),
 'tiny':(2,1,23,0,2,0,60),
 'both':(2,2,23,0,2,-1,60),
 'old':(3,2,23,0,3,-1,60),
 'cheap':(2,2,23,0,2,0,2),
 'solo':(2,1,22,0,2,0,3),
 'spare':(1,1,21,0,2,0,60)
}
def evaluate(start,stop,modes,focus=False):
    source={}
    for p in ('extra','all50thin'):
        path=WORK/(p+'.json')
        if path.exists():source.update(json.loads(path.read_text()))
    for mode in modes:
        dst=WORK/(mode+str(start)+'lean.json')
        old=json.loads(dst.read_text()) if dst.exists() else {}
        for j in range(start,stop):
            if j%5==4:continue
            power()
            k,row,spec,a=family(j)
            for setting,name in lines(k).items():
                if name not in ('ooss','oops','reacho','reachs','reachp','opp','oos','oss','chaintray','multi1','multi2'):continue
                key=f'{j}_{name}'
                if key in old:continue
                if focus:
                    item=source.get(key)
                    if not item or 'delta' in item and sum(item['delta'].get('36',[0]))==0:continue
                r=query(j,name,setting,k,row,a,MODES[mode],1100000,write=mode=='old')
                old[key]=r;dst.write_text(json.dumps(old))
            print('done',j,mode,flush=True)
if __name__=='__main__':
    start,stop,modes,*other=sys.argv[1:]
    evaluate(int(start),int(stop),modes.split(','),'focus'in other)


