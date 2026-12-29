"""Cross-layout option training. Offline code only."""
import guard
guard.pause()
import ctypes as c, subprocess, random, math, functools
from bench import D,BASE,R,core,dynamics,np,map_for,sha,time,sys,json
SEED=28640422
NX,NA=144,6
SHAPES=((NX,48),(48,),(48,32),(32,),(32,NA+1),(NA+1,))
PARAMS=("actor_0.kernel","actor_0.bias","actor_1.kernel","actor_1.bias","policy.kernel","policy.bias")
OUT=D/'train'
OUT.mkdir(exist_ok=True)
def build():
    src=D/'tempo26.cpp'
    dll=D/'tempo26.dll'
    if not dll.exists() or dll.stat().st_mtime<src.stat().st_mtime:
        cmd=['g++','-std=gnu++17','-O3','-DNDEBUG','-ffast-math','-mavx2','-mfma','-shared','-static-libgcc','-static-libstdc++','-o',str(dll),str(src)]
        subprocess.run(cmd,check=True)
    lib=c.CDLL(str(dll))
    I=c.c_int;P=c.c_void_p;F=c.c_float
    for m,t,r in [('prepare24',[I,I,I,P,P,I],I),('setup26',[],None),('bank24',[I,P],None),
                  ('roll25',[I,I,I,P,P,P,P,P,P,P,P],I),('trace25',[P,I,I,I,P,F,I,P,P],I)]:
        g=getattr(lib,m);g.argtypes=t;g.restype=r
    return lib
def flatten(p):
    return np.concatenate([v.ravel()for v in p]).astype('f')
def ptr(a):return a.ctypes.data
@functools.lru_cache(16)
def networks(j):
    out=[]
    for prefix in ('map','rl'):
        with np.load(D/'actors'/f'{prefix}{j}.npz',allow_pickle=False)as data:
            p=[]
            for n,m in enumerate(PARAMS):
                a=data[m]
                if n==0:s=(a.shape[0],96)
                elif n==2:s=(96,96)
                elif n==4:s=(96,6)
                elif n==5:s=(6,)
                else:s=(96,)
                x=np.zeros(s,'f');x[tuple(slice(0,v)for v in a.shape)]=a
                p.append(x)
        out.append(flatten(p))
    return np.concatenate(out)
@functools.lru_cache(512)
def kitchen(j):
    spec=map_for(j)
    obs=dynamics.initial(spec,SEED+43*j)
    grid=np.asarray(obs['objects'],'i').ravel()
    floor=np.flatnonzero(grid==1).astype('i')
    return grid,len(spec['grid'][0]),floor
def setup(lib,j,actors):
    grid,w,floor=kitchen(j)
    assert lib.prepare24(1,w,len(grid),ptr(grid),None,0)==2
    lib.setup26()
    if actors:lib.bank24(2,ptr(networks(j)))
    return floor
def softmax(a):
    ex=np.exp(a-a.max(1,keepdims=True))
    return ex/ex.sum(1,keepdims=True)
def model(p,x,h):
    y=np.tanh(x@p[0]+p[1])
    z=np.tanh(y@p[2]+p[3])
    logits=z@p[4]+p[5]
    return y,z,softmax(logits[:,:NA]+h),logits[:,NA]
def save(p,code,stage):
    f=OUT/f'job{code}_{stage}.npz'
    np.savez_compressed(f,**{m:w for m,w in zip('AaBbCc',p)})
    return sha(f)
def readnet(code,stage):
    with np.load(OUT/f'job{code}_{stage}.npz',allow_pickle=False)as f:return [f[m]for m in 'AaBbCc']
class Engine:
    def __init__(self,lib,code,groups=4,n=16):
        self.lib=lib
        self.groups=groups;self.n=n;sz=groups*n*400
        self.x=np.empty((sz,NX),'f');self.h=np.empty((sz,NA),'f');self.y=np.empty((sz,16),'f')
        self.counts=np.zeros(n*groups,'i')
        self.code=code
        self.rng=rng=np.random.default_rng(SEED+code*8291)
        self.p=[(rng.normal(0,.67/math.sqrt(shape[0]),shape)if len(shape)>1 else np.zeros(shape)).astype('f')for shape in SHAPES]
        self.p[4]*=.125
        self.first=[np.zeros_like(x)for x in self.p]
        self.second=[np.zeros_like(x)for x in self.p]
        self.step=0
    def play(self,iteration,greedy=False,progress=0.):
        rng=self.rng;code=self.code
        raw=flatten(self.p)
        count=0;n=self.n
        for g in range(self.groups):
            actor_share=(.03,.09,.18,.04,.19,.0,.12,.01)[code%8]
            using=(rng.random()<actor_share)
            j=int(rng.integers(0,16))if using else int(rng.integers(260,508))
            if self.code in (3,4)and not using and rng.random()<.65:j=j//4*4+int(rng.choice([0,3]))
            floor=setup(self.lib,j,using)
            cells=rng.choice(floor,(n,2))
            for pair in cells:
                if pair[0]==pair[1]:pair[1]=floor[(int(np.searchsorted(floor,pair[0]))+1)%len(floor)]
            starts=np.ascontiguousarray(cells*4+rng.integers(4,size=(n,2)),'i')
            if using:
                peers=rng.integers(0,2,n,dtype='i')
            else:
                modes=rng.integers(0,64,n,dtype='i')
                modes+=(rng.random(n)<.20).astype('i')*64+(rng.random(n)<.22).astype('i')*128
                peers=-modes-1
            temps=rng.uniform(.68,1.32,n).astype('f')
            used=self.lib.roll25(int(rng.integers(28000000,29000000)),n,int(greedy),ptr(starts),ptr(peers),ptr(temps),ptr(raw),
                                 ptr(self.x[count:]),ptr(self.h[count:]),ptr(self.y[count:]),ptr(self.counts[g*n:]))
            assert 0<used<=400*n,used
            count+=used
        assert count==self.counts.sum()
        return self.x[:count],self.h[:count],self.y[:count]
    def learn(self,iteration,progress,epochs=2):
        p=self.p
        rng=self.rng
        x,h,y=self.play(iteration,False,progress)
        start=np.cumsum(self.counts)-self.counts
        end=start+self.counts-1
        action=y[:,0].astype('i')
        dt=y[:,4]
        items=y[:,5:9]+y[:,9:13]
        delivered=items[:,3]
        code=self.code
        shape=(.18,.27,.15,.18,.29,.12,.24,.09)[code%8]
        scale=max(.33,1.-.77*progress)
        rw=delivered*(1.-.36*scale)+scale*(items[:,0]*shape+items[:,2]*.16+items[:,1]*.02)-.003*y[:,14]-.011*y[:,13]
        gamma=(.986,.989,.994,.989,.992,.987,.982,.995)[code%8]
        smooth=(.95,.966,.935,.97,.96,.935,.971,.947)[code%8]
        disc=(gamma**dt).astype('f');disc[end]=0
        pre,pre2,old,value=model(p,x,h)
        oldp=old[np.arange(len(x)),action]
        delta=rw+disc*np.roll(value,-1)-value
        adv=delta.copy()
        for steps in range(int(self.counts.max())-2,-1,-1):
            ix=start[self.counts>steps+1]+steps
            adv[ix]+=disc[ix]*smooth*adv[ix+1]
        ret=value+adv
        # Only train the actor on choices; forced operations still train state value.
        live=(h>-35.).sum(1)>1
        if live.sum()>10:
            adv=(adv-adv[live].mean())/(adv[live].std()+1.e-5)
        else:
            adv/=adv.std()+1.e-5
        keep=live|(rng.random(len(live))<.32)
        select=np.flatnonzero(keep)
        e_loss=0.
        rate=(.0021,.00165,.0018,.00225,.0018,.002,.0017,.0018)[code%8]*(1-.8*progress)
        entropy=(.023,.019,.034,.018,.023,.012,.029,.035)[code%8]*(1.-.77*progress)
        for epoch in range(epochs):
            indices=rng.permutation(select)
            for offset in range(0,len(indices),640):
                ix=indices[offset:offset+640]
                if len(ix)<48:continue
                xx=x[ix];yy=action[ix];ids=np.arange(len(ix)),yy
                a,b,prob,v=model(p,xx,h[ix])
                ratio=prob[ids]/np.maximum(oldp[ix],1.e-12)
                u=adv[ix]
                weights=np.where((ratio>1.16)&(u>0)|(ratio<.84)&(u<0),0.,u*ratio)
                entropy_grad=np.log(np.maximum(prob,1.e-8))
                e_loss+=float((-entropy_grad*prob).sum())
                policy=entropy*prob*(entropy_grad-(entropy_grad*prob).sum(1,keepdims=True))
                prob[ids]-=1
                policy+=prob*weights[:,None]
                dy=np.empty((len(ix),7),'f')
                dy[:,:6]=policy
                dy[:,6]=.32*np.clip(v-ret[ix],-1.4,1.4)
                dy/=len(ix)
                db=(dy@p[4].T)*(1-b*b)
                da=(db@p[2].T)*(1-a*a)
                grads=xx.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dy,dy.sum(0)
                self.step+=1
                alpha=rate*math.sqrt(1-.999**self.step)/(1-.9**self.step)
                for j,g in enumerate(grads):
                    m,v=self.first[j],self.second[j]
                    m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
                    p[j]-=alpha*m/(np.sqrt(v)+1.e-6)
        return [float(delivered.sum()/len(start)),float(live.mean()),float(e_loss/(len(select)*epochs)),float(len(x)/len(start))]
def main(code,steps,interval):
    lib=build()
    engine=Engine(lib,code)
    results=[];checkpoint={}
    start=time.perf_counter()
    for t in range(steps+1):
        if t:
            if t%14==0:guard.check();guard.pause()
            vals=engine.learn(t,t/steps)
            results.append(vals)
        if t%interval==0 or t==steps:
            checkpoint[t]=save(engine.p,code,t)
            elapsed=time.perf_counter()-start
            mean=np.mean(results[-70:],axis=0).round(4).tolist()if t else []
            row=dict(code=code,training_seed=SEED+code*8291,files={f:sha(D/f)for f in ('fitness.py','tempo26.cpp')},
                     stage=t,checkpoints=checkpoint,elapsed=elapsed,stats=results)
            (OUT/f'job{code}.json').write_text(json.dumps(row,indent=1),encoding='utf8')
            print('stage',code,t,mean,round(elapsed,2),guard.mem(),flush=True)
if __name__=='__main__':
    main(*map(int,sys.argv[1:4]))

