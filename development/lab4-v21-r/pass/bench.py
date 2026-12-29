from pathlib import Path
import json,os,sys,time,collections
from concurrent.futures import ProcessPoolExecutor
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
D=Path(__file__).resolve().parent
ROOT=D.parent
P=ROOT/'v20' if (ROOT/'v20').is_dir() else ROOT.parent/'lab4-v20-r'
sys.path[:0]=[str(ROOT/'base'),str(P/'build'),str(D)]
from submission import Agent,Episode
from agents20 import actor,layout,kitchen,initial,step,encode,decode,P12
from lab20 import peer
A=Agent(ROOT/'base')
BASE=Episode.act
sys.path.insert(0,str(D))
def make(name,m,seeds,i):
    if name in ('lagoon','lime','quartz'):
        a=peer(name);a.reset(seeds,i);return a
    return actor(name,m,seeds,i)

def run(job):
    m,name,modes,s,n,trace,side=job
    spec=layout(m);k=kitchen(initial(spec,1))
    rows=[]
    for mode in modes:
        if mode:
            import pass21 as c
            c.MODE=mode
            Episode.act=lambda e,o:BASE(e,o) if e.active else c.choose(e,o,BASE)
        else:Episode.act=BASE
        for i in (0,1):
            seeds=[s+j for j in range(n)]
            A.reset([x+101+i for x in seeds],i)
            B=make(name,m,[x+102-i for x in seeds],1-i)
            obs=[initial(spec,x)for x in seeds]
            if side=='both':
                for o in obs[1::2]:o['players'].reverse()
            elif i!=int(side):
                for o in obs:o['players'].reverse()
            z=[encode(k,x) for x in obs]
            logs=[dict(m=m,p=name,mode=mode,i=i,s=seed,feed=x[i]in k.feed,d=0,ready=0,still=0,lab=0,sw=0,a=0,b=0,steps=[]) for x,seed in zip(z,seeds)]
            for t in range(400):
                us=A.act_batch(obs);vs=B.act_batch(obs)
                for j,x in enumerate(z):
                    u,v=us[j],vs[j]
                    y,d=step(k,x,*((v,u) if i else (u,v)))
                    l=logs[j]
                    l['d']+=d
                    l['ready']+=int(min(x[4])==0)
                    l['still']+=int(y[1-i]==x[1-i])
                    l['lab']+=int(y[3-i]!=x[3-i])
                    l['sw']+=int(y[2+i]!=x[2+i])
                    l['a']+=int(x[3-i]==1 and y[3-i]==3)
                    l['b']+=int(x[3-i]==1 and y[3-i]==5)
                    if trace:l['steps'].append([x,u,v,d])
                    z[j]=y;obs[j]=decode(k,y,t+1)
            rows.extend(logs)
    print(m,name,[(mode,[(sum(l['d']for l in rows if l['mode']==mode and l['feed']==f),sum(l['ready']for l in rows if l['mode']==mode and l['feed']==f))for f in (True,False)])for mode in modes],flush=True)
    return rows
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('-m',nargs='+',default=['2','8']+['h'+str(6345000+i)for i in range(4)])
    p.add_argument('-p',nargs='+',default=['oak','pine','steel','birch','balanced'])
    p.add_argument('-v',type=int,nargs='+',default=[0])
    p.add_argument('-s',type=int,default=5471823)
    p.add_argument('-n',type=int,default=2)
    p.add_argument('-t',action='store_true')
    p.add_argument('--side',default='both');p.add_argument('-w',type=int,default=3)
    args=p.parse_args()
    total=[]
    with ProcessPoolExecutor(args.w)as pool:
        for r in pool.map(run,[(m,p,args.v,args.s,args.n,args.t,args.side)for m in args.m for p in args.p]):
            total.extend(r)
    (D/f'{args.tag}.json').write_text(json.dumps(total))

