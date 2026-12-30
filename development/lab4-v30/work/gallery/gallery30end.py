"""Counterfactual prefix screening on local trajectories only."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'lab4-v29'/'build'))
from common29 import *
os.environ['TEMP']=os.environ['TMP']=str(HERE)
starttime=time.monotonic()
import argparse,ctypes as c,collections
import train27 as tr,peers28
sys.path[:0]=[str(BASE/'src'),str(BUILD)]
from dynamics import encode,decode,initial,step
from core import kitchen
from gallery30window import Backup
from brigade24 import finish
def setup(names):
    script=BUILD/'gallery29probe.dll'
    dll=c.CDLL(str(script))
    for name,args,ret in [('prepare24',[tr.I,tr.I,tr.I,tr.U,tr.U,tr.I],tr.I),('setup25',[],None),('bank24',[tr.I,tr.U],None),
                            ('peek29',[tr.I]*9+[c.c_uint64,c.c_float],tr.I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    tr.file=peers28.file
    tr.setup(dll,9,names)
    return dll
def peek(fn,who,z,i,t,u):
    s=0
    for q,v in z[5][:8]:s=256*s+q+(82 if v==5 else 164 if v==9 else 0)
    return fn(who,t,i^1,*z[:4],*z[4],s,u)
def inputs(a):
    name=[];cases=[]
    for split in a.pool:
        root=WORK/'studies'/split/'gale'
        for path in sorted(root.glob('9-*.json')):
            d=read(path)
            if d['group']not in a.group or a.only and d['name'] not in a.only:continue
            if d['name'] not in name:name.append(d['name'])
            batch=np.load(path.with_suffix('.npz'))['tr']
            who=name.index(d['name'])
            assert sha(peers28.file(9,d['name']))==d['cfg']['peer']
            for i in range(2):
                for j in range(a.offset,len(d['seeds']),a.skip):
                    seed=d['seeds'][j]
                    x=batch[i,j]
                    z=((int(x[0,i]),int(x[0,i^1]),1,1,(23,23),()))
                    cases.append((d['name'],d['group'],i,j,who,x,z,np.random.default_rng(seed+2-i).random(400)))
    return name,cases
def score(a):
    budget(3220)
    spec=public()[9]
    k=kitchen(initial(spec,73))
    names,cases=inputs(a)
    dll=setup(names);peekfn=dll.peek29
    print('games',len(cases),'peers',len(names),flush=True)
    for cfg in a.settings:
        mode,policy=map(int,cfg.split(','))
        at=time.perf_counter();stats=collections.defaultdict(list)
        for b,(name,g,i,j,who,x,z,uniform) in enumerate(cases):
            if time.monotonic()-starttime>103: print('limit reached');return
            if b%24==0:budget(3220)
            unit=Backup(mode,policy)
            total=wrong=jam=skipped=0
            use=False;when=400;events=[];coop=False
            for t in range(400):
                if not use:
                    u=int(x[t,6]);v=int(x[t,7])
                    if a.verify:
                        assert z[i]==x[t,0]and z[i^1]==x[t,1]
                        u2=peek(peekfn,who,z,i,t,uniform[t]);wrong+=v!=u2
                    coop|=x[t,19]==17
                    a0=unit.intervene(k,z,i,t,coop,False,bool(x[t,18]),u)
                    if a0 is None or a0==u:unit.last=u
                    else:use=True;u=a0;when=t
                else:
                    u=unit.intervene(k,z,i,t)
                    if u is None:skipped+=1;u=4;unit.last=4
                    v=peek(peekfn,who,z,i,t,uniform[t])
                y,r=step(k,z,*((v,u)if i else(u,v)))
                if a.trace:
                    if a.trace==f'{name}/{i}/{j}' and t%11==0:print(t,z[:4],u,v,unit.goal,z[4],z[5])
                    for h in (i,i^1):
                        if z[h+2]!=y[h+2]:
                            c=z[h]//4+(-9,9,1,-1)[z[h]%4]
                            events.append((t,'U' if h==i else'P',c,z[h+2],y[h+2],z[i]//4,z[i^1]//4,z[4]))
                total+=r;jam+=k.moves[z[i]][u]//4!=y[i]//4
                z=y
            past=int(x[:,10].sum())
            if a.trace and a.trace==f'{name}/{i}/{j}':
                print(name,i,j,when,total,past);print(*events,sep='\n')
            stats[g].append([name,i,j,total,past,total-past,when,jam,wrong,skipped])
        print('mode',cfg,'runtime',round(time.perf_counter()-at,3),'cache',finish.cache_info().currsize,flush=True)
        for g,l in sorted(stats.items()):
            q=np.asarray([r[1:] for r in l],int)
            print(g,len(q),'touched',int((q[:,5]<400).sum()),'delta',q[:,4].sum(),'per',np.mean(q[:,4]).round(3),'wins/loss',sum(q[:,4]>0),sum(q[:,4]<0),'miss',q[:,-2:].sum(0).tolist(),'jams',np.round(q[:,6].mean(),2),flush=True)
            if a.detail:
                for n in sorted(set(r[0]for r in l)):
                    u=np.asarray([r[1:]for r in l if r[0]==n])
                    print(n,len(u),np.round(u[:,2:4].mean(0),2),u[:,4].sum(),np.round(u[:,5:7].mean(0),1))
        if a.save:
            path=HERE/'scores'/f'{a.save}_{mode}_{policy}.json'
            save(path,dict(config=vars(a),stats=stats))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('settings',nargs='+');parser.add_argument('--group',nargs='+',default=['pg','cold','ppo','mid','steady','steadyhalf','early','steadybc'])
    parser.add_argument('--pool',nargs='+',default=['chalk','rust'])
    parser.add_argument('--skip',type=int,default=1);parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--only',nargs='+');parser.add_argument('--save');parser.add_argument('--trace');parser.add_argument('--detail',action='store_true');parser.add_argument('--verify',action='store_true')
    score(parser.parse_args())

