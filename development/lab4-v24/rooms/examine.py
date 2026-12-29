"""Paired, single-worker, both-role evaluations from the exact V22-S or delta code."""
import argparse, json, sys, os, time, hashlib, functools, ctypes
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'build'))
from lab24 import public,opponent,sha,save,read,ANCHOR,pgroot
import numpy as np
PG=('pg24_1','pg24_2','pg19_0','pg20_0','pg22_0','pg23_0','pg22_2','pg19_2')
WARM=tuple('pg24_'+str(i)for i in range(11,16))
CHECK=('pg24_16','pg24_17')
MARINA=tuple('marina_%d_%d'%(g,i)for g in (0,1,2)for i in range(3))
MOSAIC=tuple(f'mosaic_{j}'for j in range(8))
HARBOR=tuple(f'harbor_{j}'for j in range(10))
OYSTER=tuple(f'oyster_{j}'for j in range(8))
GARDEN=MOSAIC+HARBOR+OYSTER
RULE=('balanced','delivery','patient')
DIST=('amber','lagoon','delta','fjord','jade')
POSE=('opal','lime','kiwi','apricot','lake')
MOTION=('slate','quartz','bronze','jasper','ocean')
BC=DIST+POSE+MOTION
RESERVE=tuple(f'reserve_{g}_{j}' for g in range(4) for j in range(3))
class Fixed:
    """Use the 26-channel public observation and each chef's independent sampling stream."""
    def __init__(self,name,seeds,role):
        assert name in PG+WARM+GARDEN
        file=(D/'stockroom'/name if name in GARDEN else pgroot(name[2:]))/'rl9.npz'
        assert read(file.with_suffix('.json'))['archive']==sha(file)
        with np.load(file,allow_pickle=False)as f:
            self.p=tuple(f[k]for k in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'))
        self.role=role
        self.rng=[np.random.default_rng(s)for s in seeds]
    def act_batch(self,obs):
        from policy_lib import feature_tensor
        p=self.p;out=[]
        for o,rng in zip(obs,self.rng):
            x=feature_tensor(o,self.role).reshape(-1).astype(np.float32)
            x=np.tanh(x@p[0]+p[1])
            x=np.tanh(x@p[2]+p[3])
            y=x@p[4]+p[5]
            prob=np.exp(y-y.max()).astype(float)
            out.append(int(rng.choice(6,p=prob/prob.sum())))
        return out

def partner(name,seeds,i):
    if name in PG+WARM+GARDEN:return Fixed(name,seeds,i)
    if name in MARINA:
        import outbc
        return outbc.peer(name,seeds,i)
    if name.startswith(('scratch-','wide-')):
        from scratchbench24 import Actor
        assert name.split('-')[1] in ('0','1','2','3','4') and ((name.startswith('wide-'))==(int(name.split('-')[1])>=3))
        return Actor(9,name,seeds,i)
    assert name in PG+RULE+BC
    return opponent(name,9,seeds,i)
def version(mode,src):
    if mode=='base':return ANCHOR
    a=hashlib.sha256()
    a.update(sha(src.parent/'oj.zip').encode())
    if mode in ('nominal-raw-0','second-raw-0'):
        for f in (D/'nominal.py',D/'supper'/'agent'/'tureen24.py',D/'supper'/'agent'/'banquet24.npz'):
            a.update(sha(f).encode())
        if mode=='second-raw-0':
            for f in (D/'second.py',D/'rescue'/'agent'/'rescue24.py'):
                a.update(sha(f).encode())
    elif mode=='supper':
        for f in (D/'supper'/'agent'/'tureen24.py',D/'supper'/'agent'/'banquet24.npz'):
            a.update(sha(f).encode())
    elif mode!='delta':
        script,bank,option=mode.split('-')
        for f in [D/(script+'.py')]+([] if bank=='raw'else[D/(bank+'.npz')]):
            a.update(sha(f).encode())
    return a.hexdigest()
def memory():
    p=(ctypes.c_size_t*10)()
    if os.name=='nt':
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),ctypes.sizeof(p))
    return [round(p[i]/1048576,1) for i in (1,2,7,8)]
def run(agent,mode,name,c,ident):
    f=D/c.tag/(name+'-'+mode+'.json')
    assert D in f.resolve().parents
    if f.exists() and not c.force:
        m=read(f)
        assert m['version']==ident and m['seeds']==c.seeds and m['roles']==c.roles
        return m['orders']
    cm=public()[9];k=kitchen(initial(cm,0))
    values=[];times=[];status=[];rolls=[];start=time.perf_counter()
    for i in c.roles:
        seeds=c.seeds
        p=partner(name,[t+2-i for t in seeds],1-i)
        agent.reset([t+1+i for t in seeds],i)
        obs=[initial(cm,t) for t in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs];scores=[0]*len(z)
        trace=[[]for _ in z];stats=[{}for _ in z]
        elapsed=peak=0.
        for t in range(400):
            tic=time.perf_counter()
            us=agent.act_batch(obs)
            took=time.perf_counter()-tic;elapsed+=took;peak=max(peak,took)
            vs=p.act_batch(obs)
            for j,(u,v)in enumerate(zip(us,vs)):
                assert 0<=u<6 and 0<=v<6
                e=agent.sessions[j];state=z[j];s,q,h,g,ps,it=state[i],state[1-i],state[i+2],state[3-i],state[4],state[5]
                y,n=step(k,state,*((v,u) if i else(u,v)))
                scores[j]+=n
                raw=getattr(e,'mark24',None)
                if raw:
                    stats[j][raw]=stats[j].get(raw,0)+1
                e.mark24=None
                if c.trace:
                    sn=getattr(e,'sense24',None);like=getattr(e,'room_like24',None)
                    trace[j].append([s,q,h,g,ps,it,u,v,n,raw,
                        [round(float(p),3)for p in getattr(sn,'prob',())],
                        [round(float(p),3)for p in getattr(like,'cum',())],getattr(e,'inputX',None)])
                z[j]=y;obs[j]=decode(k,y,t+1)
        values+=scores;status+=stats;times.append((elapsed,peak))
        if c.trace:save(f.with_suffix(f'.t{i}.json'),trace)
    save(f,dict(version=ident,seeds=c.seeds,roles=c.roles,orders=values,calls=status,times=times,seconds=time.perf_counter()-start))
    return values
def main():
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('--modes',nargs='+',default=['delta'])
    a.add_argument('--seed',type=int,default=6150903);a.add_argument('--stride',type=int,default=17371)
    a.add_argument('--n',type=int,default=6);a.add_argument('--roles',nargs='+',type=int,default=[0,1])
    a.add_argument('--trace',action='store_true');a.add_argument('--force',action='store_true')
    a.add_argument('--names',nargs='+',default=['rules'])
    a.add_argument('--complete',action='store_true')
    c=a.parse_args()
    assert 0<c.n<=16 and ('base' not in c.modes or c.modes==['base'])
    c.seeds=[c.seed+j*c.stride for j in range(c.n)]
    groups=dict(rules=RULE,dist=DIST,pose=POSE,motion=MOTION,bc=BC,reserve=RESERVE,pg=PG,warm=WARM,check=CHECK,mosaic=MOSAIC,harbor=HARBOR,marina=MARINA,oyster=OYSTER)
    names=[x for tag in c.names for x in groups.get(tag,(tag,))]
    assert len(set(names))==len(names)
    root=R/'base'if c.modes==['base']else R/'candidates/delta/src'
    assert sha(R/'base/oj.zip')==ANCHOR
    if c.complete:
        from lab24 import freeze
        freeze(root)
    sys.path[:0]=[str(D),str(root)]
    if 'supper' in c.modes:sys.path.insert(0,str(D/'supper'/'agent'))
    global initial,encode,step,decode,kitchen
    original=functools.lru_cache
    if not c.complete:
        functools.lru_cache=lambda maxsize=128,typed=False:original(min(maxsize,4096) if type(maxsize) is int else maxsize,typed=typed)
    from submission import Agent,Episode
    from dynamics import initial,encode,step,decode
    from core import kitchen
    functools.lru_cache=original
    if c.modes!=['base']:
        import lane24,brigade24
        normal=lane24.choose
        oldbrigade=brigade24.action
    old=np.load
    def lite(path,*args,**kwargs):
        f=old(path,*args,**kwargs)
        for file,key in (('actors19.npz','layout'),('service22.npz','map')):
            if Path(path).name==file:f.files=[n for n in f.files if not n.startswith(key) or n==key+'9']
        return f
    if not c.complete:np.load=lite
    try:agent=Agent(root)
    finally:np.load=old
    print('loaded',memory(),flush=True)
    versions={m:version(m,root)for m in c.modes}
    print('versions',versions,flush=True)
    result=[]
    for name in names:
        tic=time.perf_counter();rows=[]
        for mode in c.modes:
            if mode!='base':lane24.choose=normal;brigade24.action=oldbrigade
            if mode=='delta':pass
            elif mode=='supper':
                import tureen24
                def new_action(e,o,g):
                    u=oldbrigade(e,o,g)
                    v=tureen24.action(e,o,g,u)
                    if v is not None:e.mark24='preset'if g else 'solo'
                    return v
                def new_lane(e,o,old,prior,prob):
                    u=normal(e,o,old,prior,prob)
                    v=tureen24.choose(e,o,u)
                    if u!=v:e.mark24='adapted'
                    return v
                brigade24.action=new_action
                lane24.choose=new_lane
            elif mode!='base':
                script,tag,option=mode.split('-')
                module=__import__(script)
                book=None if tag=='raw'else lane24.load(D/(tag+'.npz'))
                if hasattr(module,'dispatch'):
                    brigade24.action=lambda e,o,g:module.dispatch(e,o,g,oldbrigade,book,int(option))
                if hasattr(module,'respond'):
                    lane24.choose=lambda e,o,old,prior,prob:module.respond(e,o,old,prior,prob,normal,book,int(option))
            rows.append(run(agent,mode,name,c,versions[mode]))
        x=np.asarray(rows)
        print(name,x.sum(1).tolist(),(x==0).sum(1).tolist(),round(time.perf_counter()-tic,1),memory(),flush=True)
        result.append(x)
    x=np.hstack(result)
    print(c.modes,x.shape,x.sum(1),x.mean(1).round(4), (x==0).sum(1), 'wins',(x>x[0]).sum(1),'loss',(x<x[0]).sum(1),flush=True)
if __name__=='__main__':main()
