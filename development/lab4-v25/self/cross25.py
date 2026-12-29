"""Check exact handoff schedules from fixed V24-R states."""
from oracle25 import *
from gatedstudy import pretty

def run(j,setting,maxslots=4,gap=50,cap=1100000,dishes=2,food=4,ticks=(0,2,12,20,27)):
    power();t0=time.process_time()
    k,row,spec,a,b=development(j)
    assert k.bridge
    layout=shelves(setting)
    info=move_book(k,layout)
    queries,refs,real,order=states(k,row,a,ticks,info)
    for i,(v,t)in enumerate(refs):
        q=list(queries[i]);q[-1]=row['base']['score'][v]-order[i]+1;queries[i]=tuple(q)
    def orient(k,s,c,m):
        if c in k.bridge:return (m,0) if s in k.feed else (0,m)
        return m,m
    name=str(WORK/'study'/'cross')
    write_problem(name+'.in',k,layout,queries,food,dishes,23,0,maxslots,orient)
    cmd=[str(WORK/'gate25.exe'),name+'.in',name+'.out',str(cap),str(max(row['base']['score'])+4),'0',str(gap)]
    power()
    with open(name+'.log','w')as file:r=subprocess.run(cmd,stderr=file,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    log=Path(name+'.log').read_text().splitlines()
    if r.returncode:
        print('failed',j,setting,log[-1],flush=True);return dict(error=log[-1])
    rows=outputs(name);delta={t:[0]*16 for t in ticks}
    last=[]
    for i,((v,t),z,orders,(n,w,d,opp,p))in enumerate(zip(refs,real,order,rows)):
        if not t:last.append(d)
        if n+orders<=row['base']['score'][v]:continue
        score=orders
        for x,y in p:z,r=step(k,z,x,y);score+=r
        assert score==n+orders
        delta[t][v]=score-row['base']['score'][v]
    count,edges=next((int(line.split()[1]),int(line.split()[3]))for line in log if line.startswith('done '))
    print('cross',j,setting,maxslots,gap,'best',min(last),'gains',[sum(x)for x in delta.values()],'states',count,'edges',edges,flush=True)
    return dict(j=j,setting=setting,maxslots=maxslots,gap=gap,gain=delta,best=min(last),states=count,edges=edges)

def layouts(k):
    q=lambda c:f'{c%k.w}{c//k.w}'
    o,b=k.onions[0],k.plates[0]
    scores=[]
    for c in k.bridge:
        r=min(k.link[c,p]for p in k.pots)
        scores.append((k.link[o,c]*1.08+r,k.link[b,c]+r*1.12,c))
    def head(i,n):return [row[2]for row in sorted(scores,key=lambda w:w[i])[:n]]
    configs={}
    for num in (2,3,4,5,7):
        on=head(0,num);bowl=head(1,min(4,num))
        entries=[q(c)+('o'if c in on else '')+('p'if c in bowl else '')for c in k.bridge if c in on or c in bowl]
        s=','.join(entries)
        configs.setdefault(s,f'{num}')
    allcols=','.join(q(c)+'op'for c in k.bridge)
    configs[allcols]='full'
    return configs

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--which',default='29,9,14,34,49')
    parser.add_argument('--cap',type=int,default=700000)
    parser.add_argument('--gap',type=int,default=32)
    parser.add_argument('--maxslots',type=int,default=3)
    a=parser.parse_args()
    f=WORK/(a.label+'.json')
    meta={}
    for j in map(int,a.which.split(',')):
        k=development(j)[0]
        for setting,name in layouts(k).items():
            r=run(j,setting,a.maxslots,a.gap,a.cap)
            meta[f'{j}_{name}']=r;f.write_text(json.dumps(meta))

