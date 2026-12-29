"""Public map 9 development episodes. No opponent identifiers are sent to the policy."""
from pathlib import Path
import sys,json,time,os,hashlib,argparse,ctypes,functools
D=Path(__file__).resolve().parent
R=D.parent
S=R/'base'
L=R/'multi/standalone/agent'
sys.path.insert(0,str(R/'build'))
from lab24 import public,opponent,pgfiles,table,read,save,sha,ANCHOR
sys.path[:0]=[str(D),str(L),str(S)]
import numpy as np
real=functools.lru_cache
functools.lru_cache=lambda maxsize=128,typed=False: real(min(maxsize,4096) if type(maxsize) is int else maxsize,typed=typed)
from submission import Agent,Episode
import lane24,sense24
from dynamics import initial,encode,step,decode
from core import kitchen
functools.lru_cache=real

def memory():
    if os.name!='nt':return []
    p=(ctypes.c_size_t*10)()
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),ctypes.sizeof(p))
    return [round(p[i]/1048576,1) for i in (1,2,7,8)]

def load():
    assert sha(S/'oj.zip')==ANCHOR
    old=np.load
    def lite(path,*args,**kwargs):
        f=old(path,*args,**kwargs)
        for file,key in (('actors19.npz','layout'),('service22.npz','map')):
            if Path(path).name==file:f.files=[n for n in f.files if not n.startswith(key) or n==key+'9']
        return f
    np.load=lite
    try: agent=Agent(S)
    finally: np.load=old
    return agent

origin=Episode.act
def lane(e,o):
    if e.active:return origin(e,o)
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
    e.sense24.update(e.k,encode(e.k,o),e.role)
    return e.sense24.sent(lane24.choose(e,o,origin,book,e.sense24.prob))
def partner(name,seeds,i):
    if name.startswith(('scratch-','wide-')):
        from scratchbench24 import Actor
        assert name.split('-')[1] in ('0','1','2','3','4') and ((name.startswith('wide-'))==(int(name.split('-')[1])>=3))
        return Actor(9,name,seeds,i)
    assert not name.startswith(('pg24_','id24_')) or name in ('pg24_1','pg24_2')
    return opponent(name,9,seeds,i)

def run(agent,c,name,mode):
    cm=public()[9];k=kitchen(initial(cm,0))
    savepath=D/c.tag/f'{name}-{mode}.json'
    if savepath.exists() and not c.force:
        trial=read(savepath)
        assert trial['seeds']==c.seeds and trial['roles']==c.roles
        return trial['orders']
    if mode=='base': Episode.act=origin
    elif mode=='lane': Episode.act=lane
    else:
        rule=__import__(mode.split('_')[0])
        Episode.mode=int(mode.split('_')[-1]) if '_' in mode else 0
        Episode.act=lambda e,o:origin(e,o) if e.active and not getattr(rule,'ALWAYS',False) else rule.choose(e,o,origin,book,bank)
    scores=[];stats=[];times=[]
    started=time.perf_counter()
    for i in c.roles:
        seeds=c.seeds
        p=partner(name,[s+2-i for s in seeds],1-i)
        agent.reset([s+1+i for s in seeds],i)
        obs=[initial(cm,s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o) for o in obs]; val=[0]*len(z);trace=[[]for _ in z];count=[[0]*15 for _ in z]
        elapsed=peak=0
        for t in range(400):
            t0=time.perf_counter()
            us=agent.act_batch(obs)
            dur=time.perf_counter()-t0;elapsed+=dur;peak=max(peak,dur)
            vs=p.act_batch(obs)
            for j,(u,v)in enumerate(zip(us,vs)):
                e=agent.sessions[j]
                s=z[j]
                y,n=step(k,s,*((v,u) if i else (u,v)))
                val[j]+=n
                if c.trace:
                    sn=getattr(e,'sense24',None); like=getattr(e,'room_like24',None)
                    trace[j].append([s[i],s[1-i],s[i+2],s[3-i],s[4],s[5],u,v,n,getattr(e,'tag',None),
                        [round(float(p),2) for p in getattr(sn,'prob',())],
                        [round(float(p),2) for p in getattr(like,'cum',())]])
                for a in (0,1):
                    m=i^a;h,g=s[2+m],y[2+m];x=s[m];c0=x//4+(-9,9,1,-1)[x%4]
                    if (u,v)[a]==5 and h!=g:
                        if c0==9:count[j][a*7]+=1
                        if h==3 and c0 in k.pots:count[j][a*7+1]+=1
                        if h==3 and c0 in k.counters:count[j][a*7+2]+=1
                        if g==3 and c0 in k.counters:count[j][a*7+3]+=1
                        if h==9 and c0==17:count[j][a*7+4]+=1
                        if g==5:count[j][a*7+5]+=1
                    if x//4==y[m]//4:count[j][a*7+6]+=1
                count[j][14]+=int(k.moves[s[i]][u]//4!=y[i]//4)
                z[j]=y;obs[j]=decode(k,y,t+1)
        scores+=val;stats+=count;times.append([elapsed,peak])
        if c.trace:save(savepath.with_suffix(f'.t{i}.json'),trace)
    save(savepath,dict(seeds=c.seeds,roles=c.roles,orders=scores,stats=stats,times=times,run=time.perf_counter()-started))
    return scores

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag'); p.add_argument('--seed',type=int,default=1392531)
    p.add_argument('--stride',type=int,default=1);p.add_argument('--offset',type=int,default=0)
    p.add_argument('--n',type=int,default=6);p.add_argument('--roles',type=int,nargs='+',default=[0,1])
    p.add_argument('--modes',nargs='+',default=['base','lane']);p.add_argument('--trace',action='store_true')
    p.add_argument('--names',nargs='+',default=['balanced','patient','delivery','amber','opal','slate','jade','lake','ocean','pg24_1','pg24_2'])
    p.add_argument('--force',action='store_true'); c=p.parse_args()
    c.seeds=[c.seed+c.offset+j*c.stride for j in range(c.n)]
    global book,bank
    book=lane24.load(L/'novel.npz');bank=sense24.load(L/'sense24.npz')
    agent=load()
    print('Loaded',memory(),flush=True)
    result=[]
    for name in c.names:
        tic=time.perf_counter()
        x=np.array([run(agent,c,name,mode) for mode in c.modes])
        print(name,x.sum(1).tolist(),(x==0).sum(1).tolist(),round(time.perf_counter()-tic,1),memory(),flush=True)
        result.append(x)
    x=np.hstack(result)
    print(c.modes,x.shape, x.sum(1), x.mean(1).round(4), (x==0).sum(1), 'wins',(x>x[0]).sum(1),'loss',(x<x[0]).sum(1),flush=True)
if __name__=='__main__':main()
