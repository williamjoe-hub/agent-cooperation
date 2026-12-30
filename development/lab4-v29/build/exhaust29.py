"""Check delayed starts and extra transfer surfaces on public layouts offline."""
from starts29 import *
from importlib import util
import ast
# Use geometry serializers without importing their old session configuration.
code=ast.parse((SRC/'geometry25.py').read_text(encoding='utf8'))
code.body=[a for a in code.body if isinstance(a,ast.FunctionDef)and a.name in ('write_problem','shelves','move_book')]
exec(compile(code,'geometry25.py','exec'))
def solve(m,geo,goal,lag=1,gap=5,cap=3850000,limit=3,small=False):
    name=f'full{m}_{geo.replace(",","-")}_l{lag}d{gap}c{limit}'+('_q'if small else'')
    output=OUT/name
    status=output.with_suffix('.json')
    if status.exists():return
    budget(4410)
    ti=time.perf_counter()
    inp=output.with_suffix('.in');out=output.with_suffix('.out')
    spec=public()[m];k=kitchen(initial(spec,1))
    layout=shelves(geo)
    _,_,_,index,_,_=move_book(k,layout)
    d=k.dist[k.onions[0]];p=k.dist[k.plates[0]]
    info={}
    for u,v in itertools.permutations(sorted(k.moves),2):
        if u//4==v//4:continue
        if small and min(d.get(u,99),d.get(v,99))>1:continue
        info.setdefault((index[u],index[v]),[]).append((u,v))
    queries=[(u,v,0,0,23,23,0,400,goal)for u,v in info]
    write_problem(inp,k,layout,queries,food=3,dishes=2,early=23,lag=lag,limit=limit)
    cmd=[str(EXE),str(inp),str(out),str(cap),str(goal),'0',str(gap)]
    logf=output.with_suffix('.log')
    with logf.open('wb')as log:
        r=subprocess.run(cmd,cwd=OUT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=False)
    if r.returncode:
        print(name,'cap',logf.read_text().splitlines()[-1],flush=True)
        return
    rows=out.read_text(encoding='ascii').splitlines()
    assert len(rows)==len(info)
    best=999;count=0;n=0
    for j,(line,positions) in enumerate(zip(rows,info.values())):
        n+=len(positions);idx,score,target,due,_,*pg=line.split()
        best=min(best,int(due));assert int(idx)==j
        if int(due)>400:continue
        moves=[divmod(ord(a)-48,6)for a in pg[0]]
        u,v=positions[0]
        state=(u,v,1,1,(23,)*len(k.pots),())
        num=0
        for x,y in moves:state,r=step(k,state,x,y);num+=r
        assert num>=goal,(num,goal,u,v)
        count+=len(positions)
    data=dict(m=m,goal=goal,geo=geo,lag=lag,gap=gap,limit=limit,total=n,success=count,min=best,
        inputs=memo([SRC/'geometry25.py',EXE,inp,out]),seconds=round(time.perf_counter()-ti,2))
    save(status,data)
    print(name,best,count,'/',n,data['seconds'],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('m',type=int);q.add_argument('goal',type=int);q.add_argument('geo',nargs='+')
    q.add_argument('--lag',nargs='+',type=int,default=[2]);q.add_argument('--gap',type=int,default=5);q.add_argument('--cap',type=int,default=3850000)
    q.add_argument('--small',action='store_true');q.add_argument('--limit',type=int,default=3)
    a=q.parse_args()
    for lag in a.lag:
        for name in a.geo:solve(a.m,name,a.goal,lag,a.gap,a.cap,a.limit,a.small)
