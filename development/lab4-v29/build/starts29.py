"""Verify the whole finite start space on the public maps; no benchmark seeds are used."""
from common29 import *
import subprocess,itertools,collections,argparse
sys.path.insert(0,str(BASE/'src'))
from core import kitchen
from dynamics import encode,initial,step
from coord import load_library,connect,distance,route
SRC=TOP/'lab4-v26/self'
EXE=TOP/'lab4-v25/self/gate25.exe'
OUT=BUILD/'openings'
OUT.mkdir(exist_ok=True)
def original(k,m):
    key=tuple(map(tuple,initial(public()[m],1)['objects']))
    return load_library(BASE/'src/shortcuts24.npz')[key]
def setup(m,tag):
    lines=(SRC/(tag+'.in')).read_text(encoding='ascii').splitlines()
    n,j=map(int,lines[0].split())
    poses=[int(line.split()[0])for line in lines[1:n+1]]
    counts=1+n+j
    loc=int(lines[counts].split()[0])
    queries=counts+1+loc+j
    assert int(lines[queries])==len(lines)-queries-1
    output=OUT/tag
    info={}
    spec=public()[m];k=kitchen(initial(spec,1))
    ix={x:i for i,x in enumerate(poses[:j])}
    for i,x in enumerate(poses[j:]):
        for p in range(4):
            ix.setdefault((x//4)*4+p,i+j)
    assert set(ix)==set(k.moves)
    for u,v in itertools.permutations(sorted(k.moves),2):
        if u//4==v//4:continue
        info.setdefault((ix[u],ix[v]),[]).append((u,v))
    return output,k,info,lines[:queries]
def run(m,tag,goal,gap,cap):
    budget(2630)
    prefix,k,info,head=setup(m,tag)
    output=OUT/(tag+'_g'+str(gap))
    status=output.with_suffix('.json')
    if status.exists():return
    ti=time.perf_counter()
    inp=output.with_suffix('.in');out=output.with_suffix('.out')
    lines=head+[str(len(info))]+[f'{u} {v} 0 0 23 23 0 400 {goal}'for u,v in info]
    inp.write_text('\n'.join(lines)+'\n',encoding='ascii')
    cmd=[str(EXE),str(inp),str(out),str(cap),str(goal),'0',str(gap)]
    with output.with_suffix('.log').open('wb')as log:
        subprocess.run(cmd,cwd=OUT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
    rows=out.read_text(encoding='ascii').splitlines()
    assert len(rows)==len(info)
    prior=original(k,m)
    wins=[];counts=collections.Counter();n=0;best=999
    def accept(u,v):
        z=(u,v,1,1,(23,)*len(k.pots),())
        if not any(max(distance(k,a)[u],distance(k,b)[v])+d[-1]<=400 for (a,b),d,moves in prior if len(d)>=goal):return False
        path=connect(k,z,prior)
        return path and len(path)<=400
    for j,(line,positions) in enumerate(zip(rows,info.values())):
        n+=len(positions);idx,score,target,due,_,*p=line.split()
        best=min(best,int(due));assert int(idx)==j
        if int(due)>400:continue
        moves=[divmod(ord(a)-48,6)for a in p[0]]
        for u,v in positions:
            state=(u,v,1,1,(23,)*len(k.pots),())
            num=0
            for x,y in moves:
                state,r=step(k,state,x,y);num+=r
            assert num==goal,(num,goal,u,v)
            exists=int(accept(u,v))
            if not exists:wins.append((u,v,j,int(due)))
            counts[exists]+=1
    result=dict(source=tag,m=m,goal=goal,gap=gap,total=n,prior=counts[1],new=counts[0],wins=wins,min=best,
        inputs=memo([SRC/(tag+'.in'),EXE,inp,out,BASE/'src/shortcuts24.npz']),seconds=round(time.perf_counter()-ti,2))
    save(status,result)
    print(tag,gap,'potential additions',len(wins),'of',n,'overlap',counts[1],'min',best,'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('m',type=int);q.add_argument('goal',type=int);q.add_argument('tags',nargs='+')
    q.add_argument('--gap',type=int,default=4);q.add_argument('--cap',type=int,default=2400000)
    a=q.parse_args()
    for name in a.tags:run(a.m,name,a.goal,a.gap,a.cap)

