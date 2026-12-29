"""Single-process paired simulations of the public multiroom kitchen."""
import argparse,ctypes,functools,gzip,hashlib,json,os,sys,time,zipfile
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parent;OLD=R.parent/'lab4-v24';SRC=R/'base'
if os.name=='nt':
    assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
sys.path[:0]=[str(R/'build'),str(OLD/'build')]
from allow24 import available,guard
from lab24 import pgroot,opponent,read,sha,save,legacy
sys.path[:0]=[str(D),str(SRC)]
import numpy as np
from dynamics import initial,encode,decode,step
from core import kitchen
import brigade24,submission,router24,flight24
from submission import Agent
ANCHOR='f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357'
MOSAIC=tuple(f'mosaic_{j}'for j in range(8));GARDEN=tuple(f'garden_{j}'for j in range(6))
WARM=tuple(f'pg24_{j}'for j in range(11,16))
FRESH=('scratch-0-64','scratch-1-96','scratch-2-32','scratch-2-96','wide-3-120','wide-4-104')
RECRUIT=tuple(f'new-{i}-{epoch}' for i in (0,1) for epoch in (32,64,96,128))
BONUS=tuple(f'new-{i}-{epoch}'for i in(3,4)for epoch in (32,64,96))
RESERVE=tuple(f'new-2-{epoch}'for epoch in (32,64,96,128))
RULE=('balanced','delivery','patient')
BC=('amber','opal','slate','lagoon','kiwi','quartz','jade','lake','ocean')
AURORA=tuple(f'aurora_{j}'for j in range(8))
HAVEN=tuple(f'haven_{j}'for j in range(10))
COMET=tuple(f'comet_{g}_{j}'for g in(0,1)for j in(0,1,2))
COMET_HOLD=tuple(f'comet_{g}_{j}'for g in(2,3)for j in(0,1,2))
SETS=dict(comet=COMET,verifybc=COMET_HOLD,bonus=BONUS,aurora=AURORA,haven=HAVEN,warm=WARM,mosaic=MOSAIC,garden=GARDEN,pg=MOSAIC+WARM+GARDEN,fresh=FRESH,rules=RULE,bc=BC,recruit=RECRUIT,reserve=RESERVE)
MAP=dict(read(R/'public-maps.json')[9],split='public')
assert Path(submission.__file__).resolve().parent==SRC
def verify():
    f=SRC/'oj.zip'
    assert sha(f)==ANCHOR
    with zipfile.ZipFile(f)as z:
        for name in z.namelist():assert (SRC/name).read_bytes()==z.read(name)
def mem():
    if os.name!='nt':return 0
    r=(ctypes.c_size_t*10)()
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(r),ctypes.sizeof(r))
    return round(r[7]/1048576,1)
def pack(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix('.partial'+str(os.getpid()))
    b=json.dumps(data,separators=(',',':'),default=int).encode()
    tmp.write_bytes(gzip.compress(b,compresslevel=1,mtime=0));tmp.replace(file)
def unpack(file):
    return json.loads(gzip.decompress(file.read_bytes()))
def weights(name):
    if name in MOSAIC+GARDEN:path=OLD/'rooms'/'stockroom'/name/'rl9.npz'
    elif name in AURORA+HAVEN:path=D/'stockroom'/name/'rl9.npz'
    elif name in WARM:path=pgroot(name[2:])/'rl9.npz'
    elif name in FRESH+RECRUIT+RESERVE+BONUS:
        if name in FRESH:
            from scratchbench24 import target
            path=target(name,9)
        else:
            _,run,ep=name.split('-')
            path=R/'build'/'partners'/f'peer_9_{run}'/f'net{ep}.npz'
        assert read(path.parent/'current.json')['checkpoints'][name.split('-')[-1]]==sha(path)
        return path
    else:raise ValueError(name)
    assert read(path.with_suffix('.json'))['archive']==sha(path)
    return path
class Fixed:
    def __init__(self,name,seeds,role):
        from policy_lib import feature_tensor
        self.fn=feature_tensor
        self.role=role
        self.rng=[np.random.default_rng(s)for s in seeds]
        with np.load(weights(name),allow_pickle=False)as f:
            self.p=tuple(f[k]for k in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'))
    def act_batch(self,obs):
        out=[];A,a,B,b,C,c=self.p
        for o,rng in zip(obs,self.rng):
            x=self.fn(o,self.role).reshape(-1).astype(np.float32)
            y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            p=np.exp(y-y.max()).astype(float)
            out.append(int(rng.choice(6,p=p/p.sum())))
        return out
class Fresh:
    def __init__(self,name,seeds,role):
        from policy_lib import feature_tensor
        self.fn=feature_tensor;self.role=role
        self.rng=[np.random.default_rng(s)for s in seeds]
        with np.load(weights(name),allow_pickle=False)as f:
            self.idx=f['idx'];self.scale=f['scale']
            self.p=tuple(f[k]for k in 'AaBbCc')
    def act_batch(self,obs):
        x=np.stack([self.fn(o,self.role).ravel()[self.idx]for o in obs])*self.scale
        A,a,B,b,C,c=self.p
        y=(np.tanh(np.tanh(x@A+a)@B+b)@C+c)[:,:6]
        p=np.exp(y-y.max(1,keepdims=True)).astype(float)
        p/=p.sum(1,keepdims=True)
        return [int(rng.choice(6,p=v))for rng,v in zip(self.rng,p)]
def partner(name,seeds,i):
    if name in FRESH+RECRUIT+RESERVE+BONUS:return Fresh(name,seeds,i)
    if name in MOSAIC+GARDEN+WARM+AURORA+HAVEN:return Fixed(name,seeds,i)
    if name in COMET+COMET_HOLD:
        from bcfit import peer
        return peer(name,seeds,i)
    assert name in BC+RULE,name
    return opponent(name,9,seeds,i)
def build(mode):
    if mode=='base':return ANCHOR
    script=mode.split('_')[0]
    module=__import__(script)
    h=hashlib.sha256(ANCHOR.encode())
    for f in [D/(script+'.py')]+[D/n for n in getattr(module,'DEPS',())]:
        h.update(sha(f).encode())
    return h.hexdigest()
original=brigade24.action
def patch(mode):
    brigade24.action=original
    if mode=='base':return
    script,*rest=mode.split('_')
    module=__import__(script)
    if rest:module.OPTION=int(rest[0])
    def updated(e,o,g):
        move=original(e,o,g)
        return module.action(e,o,g,move)
    brigade24.action=updated
def observe(e):
    if not hasattr(e,'record24'):return
    s=e.sense24;r=e.track24;w=e.record24
    ps=getattr(r,'skill',(0,)*6)
    ll=w.stat.features()
    def quant(x):return int(round(x*1000))
    return [r.t,min(s.loss),r.drought,r.delay,r.same,s.frozen,s.clash,s.quiet,
            w.fed,w.cups,w.held,w.sold,w.takes,w.since,w.static,
            quant(s.prob[6]),quant(sum(s.prob[:3])),quant(max(r.fit.cum[3:])/max(1,r.fit.n)),
            quant(ll[0]),quant(ll[5]),quant(ps[4]),quant(ps[5])]
def run(agent,c,name,mode):
    path=D/c.tag/(name+'-'+mode+'.json')
    assert D in path.resolve().parents
    stamp=build(mode)
    if path.exists()and not c.force:
        out=read(path)
        assert out['version']==stamp and out['seeds']==c.seeds and out['roles']==c.roles
        if c.trace:assert path.with_suffix('.gz').exists()
        return out
    tic=time.monotonic()
    patch(mode)
    all_s=[];all_stats=[];all_times=[];all_trace=[];zm=[]
    for i in c.roles:
        obs=[initial(MAP,t)for t in c.seeds]
        for o in obs[1::2]:o['players'].reverse()
        k=kitchen(obs[0]);z=[encode(k,o)for o in obs]
        p=partner(name,[t+2-i for t in c.seeds],1-i)
        agent.reset([t+1+i for t in c.seeds],i)
        scores=[0]*len(z);stats=[[0]*22 for _ in z];trace=[[] for _ in z]
        elapsed=peak=0.
        for t in range(400):
            start=time.perf_counter();us=agent.act_batch(obs)
            took=time.perf_counter()-start;elapsed+=took;peak=max(peak,took)
            vs=p.act_batch(obs)
            for j,(u,v) in enumerate(zip(us,vs)):
                assert u in range(6)and v in range(6)
                e=agent.sessions[j];row=z[j]
                state,n=step(k,row,*((v,u)if i else(u,v)))
                scores[j]+=n
                a=stats[j]
                for chef in (0,1):
                    r=i^chef;h=row[2+r];g=state[2+r];cell=brigade24.face(row[r])
                    a[9*chef+0]+=int(h!=g and g==3 and cell==9)
                    a[9*chef+1]+=int(h!=g and g==5)
                    a[9*chef+2]+=int(h!=g and g==9)
                    a[9*chef+3]+=int(h!=g and h==9 and cell==17)
                    a[9*chef+4]+=int(h!=g and h==3 and cell in k.pots)
                    a[9*chef+5]+=int(h!=g and h==3 and cell in k.counters)
                    a[9*chef+6]+=int(h!=g and g==3 and cell in k.counters)
                    a[9*chef+7]+=int(row[r]//4==state[r]//4)
                    a[9*chef+8]+=int(k.moves[row[r]][v if chef else u]//4!=state[r]//4)
                a[18]+=int(e.active)
                a[19]+=int(u==4)
                a[20]+=int(getattr(e,'take25',False))
                a[21]+=int(getattr(e,'observe25',0)!=0)
                if c.trace:
                    trace[j].append([row[i],row[1-i],row[2+i],row[3-i],row[4],row[5],u,v,n,observe(e),getattr(e,'observe25',0)])
                z[j]=state;obs[j]=decode(k,state,t+1)
        all_times.append([elapsed,peak]);all_s+=scores;all_stats+=stats
        if c.trace:all_trace+=trace
        zm.append(mem())
    if c.trace:pack(path.with_suffix('.gz'),all_trace)
    out=dict(name=name,m=9,version=stamp,seeds=c.seeds,roles=c.roles,orders=all_s,stats=all_stats,times=all_times,seconds=round(time.monotonic()-tic,3),commit=zm)
    save(path,out)
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--modes',nargs='+',default=['base'])
    p.add_argument('--names',nargs='+',default=['mosaic'])
    p.add_argument('--n',type=int,default=6)
    p.add_argument('--seed',type=int,default=7778301);p.add_argument('--stride',type=int,default=12323)
    p.add_argument('--roles',type=int,nargs='+',default=[0,1])
    p.add_argument('--trace',action='store_true');p.add_argument('--force',action='store_true')
    c=p.parse_args()
    c.seeds=[c.seed+j*c.stride for j in range(c.n)]
    names=[k for g in c.names for k in SETS.get(g,[g])]
    assert 0<c.n<=16 and len(set(names))==len(names)
    verify();guard(3200)
    agent=Agent(SRC)
    print('ready',mem(),available(),flush=True)
    allscores=[]
    for name in names:
        if (D/'PAUSE').exists():break
        tic=time.monotonic()
        vals=[run(agent,c,name,mode)for mode in c.modes]
        x=np.array([v['orders']for v in vals])
        print(name,x.sum(1).tolist(),(x==0).sum(1).tolist(),round(time.monotonic()-tic,2),mem(),flush=True)
        allscores.append(x)
    if allscores:
        a=np.hstack(allscores)
        print(c.modes,a.shape,a.sum(1),a.mean(1).round(4),'zero',(a==0).sum(1),'wins',(a>a[0]).sum(1),'loss',(a<a[0]).sum(1),flush=True)
if __name__=='__main__':main()

