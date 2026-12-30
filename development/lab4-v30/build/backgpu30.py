from swiftgraph30 import Recorder
"""GPU rollout and policy optimization. All CUDA code and buffers are training side only."""
from pierboard30 import *
import mingle30 as mix
import transitmap30 as road
import cuda30 as gpu
import math,time
SIZES=[(1792,192),(192,),(192,96),(96,),(96,288),(288,)]
LEN=sum(math.prod(v)for v in SIZES)
TAG='AaBbCc'
def model_init(seed):
    rng=np.random.default_rng(seed)
    def pair(shape,i):
        if len(shape)==1:return np.zeros(shape,'f')
        return rng.normal(size=shape).astype('f')*(.15 if i==4 else 1.28)/math.sqrt(shape[0])
    return np.concatenate([pair(v,i).ravel()for i,v in enumerate(SIZES)]).astype('f')
def model_read(path):
    with np.load(path)as z:
        vals=[z[q]for q in TAG]
        assert [v.shape for v in vals]==SIZES
    return tr.joined(vals)
def model_split(data):
    i=0;d={}
    for s,k in zip(SIZES,TAG):
        d[k]=data[i:i+math.prod(s)].reshape(s);i+=math.prod(s)
    return d
class Multiply(gpu.Matrix):
    def gemm(self,a,b,c,m,n,k,ta=0,tb=0,fast=True):
        pa=a.ptr if isinstance(a,gpu.Storage)else a
        pb=b.ptr if isinstance(b,gpu.Storage)else b
        pc=c.ptr if isinstance(c,gpu.Storage)else c
        lda=m if ta else k;ldb=k if tb else n
        if fast:rc=self.blas.cublasGemmEx(self.handle,tb,ta,n,m,k,gpu.B(self.one),pb,0,ldb,pa,0,lda,gpu.B(self.zero),pc,0,n,77,-1)
        else:rc=self.blas.cublasSgemm_v2(self.handle,tb,ta,n,m,k,gpu.B(self.one),pb,ldb,pa,lda,gpu.B(self.zero),pc,n)
        if rc:raise RuntimeError('gemm',rc)
def offsets(x):
    f=[];i=0
    for shape in SIZES:f.append(x.offset(i*4));i+=math.prod(shape)
    return f
class Trainer:
    def __init__(self,n,batch,initial,fast=True):
        self.n=n;self.batch=batch;self.fast=fast
        self.ctx=gpu.init();self.mm=Multiply()
        source='\n'.join((P/file).read_text('utf8')for file in ['junctionscene30.h','mingle30.h','junction30.h','strait30.h','wake30.h','odyssey30.h','transit30.h','backroll30.cu','transitgrad30.cu'])
        line='const float *base=bank+e[i].peer*NPARAM;'
        assert source.count(line)==1
        source=source.replace(line,line+'\n    if(base[0]>=4096.f){mingle::player(g,z,base,e[i].temperature,uniforms[2*i+1],result+i);return;}')
        self.mod=gpu.jit(source)
        for name in ('pier_start','pier_peer','pier_input','pier_advance','odyssey_project','learn_gather','learn_activate','learn_gradient','learn_deriv','learn_bias','learn_norm','learn_opt'):
            setattr(self,name,gpu.bind(self.mod,name))
        self.items=[]
        def mem(count,zero=False):
            f=gpu.Storage(4*int(count))
            if zero:f.zero()
            self.items.append(f);return f
        self.weight=mem(LEN);self.ema=mem(LEN)
        self.weight.set(initial);self.ema.set(initial)
        self.current=offsets(self.weight);self.slow=offsets(self.ema)
        self.mu=mem(LEN,True);self.var=mem(LEN,True);self.dw=mem(LEN);self.dptr=offsets(self.dw)
        self.episode=mem(n*6);self.geo=mem(mix.GEO+41472);self.uniform=mem(n*400*2)
        self.peers=mem(128*(L*26*96+96+96*96+96+96*6+6))
        self.lanes=mem(1024*n);self.info=mem(32)
        self.feed=mem(n*400*1792,True);self.hints=mem(n*400*1568,True);self.rec=mem(n*400*16,True)
        self.trace=mem(n*400*12)
        self.enemy=mem(n);self.demo=mem(n*400)
        r=max(n,batch)
        self.act=[mem(r*i,True)for i in (1792,192,96,288)]
        self.dact=[None]+[mem(r*i)for i in (192,96,288)]
        self.ind=mem(batch);self.data=mem(8*batch);self.scale=mem(1);self.metrics=mem(8)
        self.updates=0
        self.recorder=Recorder(self)
    def close(self):
        self.recorder.close()
        for q in self.items:q.close()
        self.mm.close();gpu.close(self.mod)
    def params(self,slow=True):
        return (self.ema if slow else self.weight).get(np.empty(LEN,'f'))
    def forward(self,x,v,n,fast=True):
        left=x
        for i,(k,d)in enumerate(((1792,192),(192,96),(96,288))):
            y=self.act[i+1];self.mm.gemm(left,v[2*i],y,n,d,k,fast=fast)
            self.learn_activate(n*d,y,v[2*i+1],n,d,int(i==2),block=256)
            left=y
        self.odyssey_project(n,left,n,block=128)
        return left
    def learn(self,select,target,rate,eta=1.,ent=.012,aux=.069,coeff=.45,ppo=.16,clip=.68,report=False):
        n=len(select)
        assert n<=self.batch and select.dtype==np.int32 and target.dtype==np.float32
        self.ind.set(select);self.data.set(target)
        x=self.act[0]
        self.learn_gather(n*1792,self.ind,self.feed,x,n,block=256)
        y=self.forward(x,self.current,n,self.fast)
        if report:self.metrics.zero()
        self.learn_gradient(n,self.ind,y,self.hints,self.data,n,float(eta),float(ent),float(aux),float(coeff),float(ppo),
            self.dact[3],self.metrics if report else gpu.P(),block=128)
        for r in (2,1,0):
            k,d=SIZES[2*r]
            dy=self.dact[r+1]
            self.mm.gemm(self.act[r],dy,self.dptr[2*r],k,d,n,ta=1,fast=self.fast)
            self.learn_bias(d,self.dptr[2*r+1],dy,n,d,block=128)
            if r:
                dx=self.dact[r]
                self.mm.gemm(dy,self.current[2*r],dx,n,k,d,tb=1,fast=self.fast)
                self.learn_deriv(n*k,dx,self.act[r],n*k,block=256)
        self.scale.zero()
        self.learn_norm(LEN,self.dw,self.scale,LEN,block=256)
        self.updates+=1
        lr=rate*math.sqrt(1.-.999**self.updates)/(1.-.9**self.updates)
        blend=max(.016,1./(self.updates+1))
        self.learn_opt(LEN,self.weight,self.dw,self.mu,self.var,self.scale,self.ema,float(lr),float(blend),float(rate*1e-4),float(clip),LEN,block=256)
        if report:return self.metrics.get(np.empty(8,'f'))[:5]
    def rollout(self,config,seed,greedy=False,eta=1.,shape=.7,span=0,copies=1,teacher=None,debug=False,cut=0,prefix=None,match=None,fork=False):
        n=self.n;assert n==len(config)and config.dtype==np.int32 and n%copies==0
        assert 0<=cut<400 and span==0 and teacher is None
        turns=400-cut
        if cut:
            self.demo.set(np.ascontiguousarray(prefix[:cut],dtype='u1'))
        self.episode.set(config)
        rng=np.random.default_rng(seed)
        noise=rng.random((400,n,2),dtype='f')
        if copies>1 and not span:
            # Different actions at each state, identical partner innovations.
            # Independent own noise is necessary for a valid leave-one-out return.
            group=noise.reshape(400,n//copies,copies,2)
            group[:,:,:,1]=group[:,:,:1,1].copy()
        elif copies>1:
            assert span and 400%span==0 and teacher is None and greedy in (0,2)
            # Stratify the initial plan choice. Later draws match for both players:
            # identical decisions now have identical payoffs, even in long forks.
            noise.reshape(400,n//copies,copies,2)[:]=noise[:,::copies,None,:].copy()
            offsets=np.arange(copies,dtype='f')/copies
            a=noise[::span,:,0].reshape(400//span,n//copies,copies)
            a[:]=(a+offsets)%1.
            if greedy==2:
                # Enter every prescribed counterfactual only at the fork itself.
                # Negative values index alternatives without using any peer randomness.
                a[:]=-1.-np.arange(copies,dtype='f')
        if match is not None:
            assert match.shape==(400,n)
            noise[:,:,1]=match
        noise=noise[cut:].copy()
        if fork:
            assert copies>1 and greedy==2
            noise[0,:,0]=-1.-np.arange(n,dtype='f')%copies
        continuation=[]
        self.uniform.set(noise)
        if teacher is not None:self.demo.set(teacher)
        def roll():
            self.pier_start(n,self.lanes,self.episode,n,self.info,self.geo,self.demo,cut,block=128)
            for t in range(turns):
                x=self.feed.offset(t*n*1792*4);h=self.hints.offset(t*n*1568*4);rec=self.rec.offset(t*n*16*4)
                u=self.uniform.offset(t*n*8)
                if span and t and t%span==0:
                    # Read all branch end values before any lane is reset. Only macro
                    # identifiers are cleared, as also required for the next window.
                    self.pier_input(n,self.geo,self.lanes,x,h,n,t,0,1,1,block=32)
                    estimate=self.forward(x,self.slow,n,True)
                    continuation.append(estimate.get(np.empty((n,288),'f'))[:,16].copy())
                self.pier_input(n,self.geo,self.lanes,x,h,n,t,span,copies,int(teacher is not None),block=32)
                if teacher is None:
                    self.pier_peer(n*96,self.geo,self.lanes,self.episode,self.peers,u,self.enemy,n,block=96)
                    y=self.forward(x,self.slow if greedy else self.current,n,self.fast and greedy==0)
                else:y=self.act[-1]
                self.pier_advance(n,self.geo,self.lanes,y,h,self.enemy,u,rec,n,int(greedy),
                        self.demo.offset(t*n*4)if teacher is not None else gpu.P(),float(eta),float(shape),
                        self.trace.offset(t*n*12*4)if debug else gpu.P(),block=64)
        if not (greedy or debug or span or teacher is not None) and cut==21:
            # copies has no effect on these kernels when the whole game runs without forks.
            self.recorder.run((float(eta),float(shape)),roll)
        else:roll()
        results=self.rec.get(np.empty((turns,n,16),'f'))
        info=self.info.get(np.empty(3,'i'))
        assert info[0]<4096 and info[2]==24,info
        if continuation:
            results[span-1:-1:span,:,11]=np.asarray(continuation)
        if debug:return results,self.trace.get(np.empty((turns,n,12),'i')),noise
        return results

def config(n,starts,names,rng,copies=1,lo=.86,hi=1.16):
    count=n//copies
    m=np.zeros((count,6),'i')
    m[:,0]=rng.integers(0,2,count)
    m[:,1:3]=starts[rng.integers(0,len(starts),count)]
    m[:,3]=rng.integers(0,len(names),count)
    m[:,4]=rng.uniform(lo,hi,count).astype('f').view('i')
    return np.repeat(m,copies,0)
