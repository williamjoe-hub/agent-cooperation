"""GPU rollout and policy optimization. All CUDA code and buffers are training side only."""
from pierboard30 import *
import cuda30 as gpu
import math,time
SIZES=[(896,192),(192,),(192,96),(96,),(96,160),(160,)]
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
        source='\n'.join((P/file).read_text('utf8')for file in ['portscene30.h','port30.h','banyan30.h','banyanroll30.cu','banyangrad30.cu'])
        self.mod=gpu.jit(source)
        for name in ('pier_start','pier_peer','pier_input','pier_advance','banyan_adjust','learn_gather','learn_activate','learn_gradient','learn_deriv','learn_bias','learn_norm','learn_opt'):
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
        self.episode=mem(n*6);self.geo=mem(PAD+L*324*L);self.uniform=mem(n*400*2)
        self.peers=mem(128*(L*26*96+96+96*96+96+96*6+6))
        self.lanes=mem(320*n);self.info=mem(32)
        self.feed=mem(n*400*896,True);self.hints=mem(n*400*1040,True);self.rec=mem(n*400*16,True)
        self.trace=mem(n*400*12)
        self.enemy=mem(n);self.demo=mem(n*400)
        r=max(n,batch)
        self.act=[mem(r*i,True)for i in (896,192,96,160)]
        self.dact=[None]+[mem(r*i)for i in (192,96,160)]
        self.ind=mem(batch);self.data=mem(8*batch);self.scale=mem(1);self.metrics=mem(8)
        self.updates=0
    def close(self):
        for q in self.items:q.close()
        self.mm.close();gpu.close(self.mod)
    def params(self,slow=True):
        return (self.ema if slow else self.weight).get(np.empty(LEN,'f'))
    def forward(self,x,v,n,fast=True):
        left=x
        for i,(k,d)in enumerate(((896,192),(192,96),(96,160))):
            y=self.act[i+1];self.mm.gemm(left,v[2*i],y,n,d,k,fast=fast)
            self.learn_activate(n*d,y,v[2*i+1],n,d,block=256)
            left=y
        self.banyan_adjust(n,left,n,block=128)
        return left
    def learn(self,select,target,rate,eta=1.,ent=.012,aux=.069,coeff=.45,ppo=.16,clip=.68,report=False):
        n=len(select)
        assert n<=self.batch and select.dtype==np.int32 and target.dtype==np.float32
        self.ind.set(select);self.data.set(target)
        x=self.act[0]
        self.learn_gather(n*896,self.ind,self.feed,x,n,block=256)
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
    def rollout(self,config,seed,greedy=False,eta=1.,shape=.7,span=0,copies=1,teacher=None,debug=False):
        n=self.n;assert n==len(config)and config.dtype==np.int32 and n%copies==0
        self.episode.set(config)
        rng=np.random.default_rng(seed)
        noise=rng.random((400,n,2),dtype='f')
        if copies>1:
            for j in range(1,copies):noise[:,j::copies,1]=noise[:,::copies,1]
        self.uniform.set(noise)
        if teacher is not None:self.demo.set(teacher)
        self.pier_start(n,self.lanes,self.episode,n,self.info,block=128)
        for t in range(400):
            x=self.feed.offset(t*n*896*4);h=self.hints.offset(t*n*1040*4);rec=self.rec.offset(t*n*16*4)
            u=self.uniform.offset(t*n*8)
            self.pier_input(n,self.geo,self.lanes,x,h,n,t,span,copies,int(teacher is not None),block=32)
            if teacher is None:
                self.pier_peer(n*96,self.geo,self.lanes,self.episode,self.peers,u,self.enemy,n,block=96)
                y=self.forward(x,self.slow if greedy else self.current,n,self.fast and not greedy)
            else:y=self.act[-1]
            self.pier_advance(n,self.geo,self.lanes,y,h,self.enemy,u,rec,n,int(greedy),
                    self.demo.offset(t*n*4)if teacher is not None else gpu.P(),float(eta),float(shape),
                    self.trace.offset(t*n*12*4)if debug else gpu.P(),block=64)
        results=self.rec.get(np.empty((400,n,16),'f'))
        info=self.info.get(np.empty(3,'i'))
        assert info[0]<1280 and info[2]==24,info
        if debug:return results,self.trace.get(np.empty((400,n,12),'i')),noise
        return results
def config(n,starts,names,rng,copies=1,lo=.86,hi=1.16):
    count=n//copies
    m=np.zeros((count,6),'i')
    m[:,0]=rng.integers(0,2,count)
    m[:,1:3]=starts[rng.integers(0,len(starts),count)]
    m[:,3]=rng.integers(0,len(names),count)
    m[:,4]=rng.uniform(lo,hi,count).astype('f').view('i')
    return np.repeat(m,copies,0)
if __name__=='__main__':
    from wharffit30 import roster
    n=int(sys.argv[1]);m=int(sys.argv[2])
    k,board,geo=layout(public()[m])
    net=Trainer(n,2048,model_init(71392))
    team=roster(m,'pure')
    net.geo.set(geo)
    net.peers.set(np.stack([encode_net(locate(m,q),board)for q in team]))
    poses=np.array([tr.encode(k,tr.initial(public()[m],j+125))[:2]for j in range(n)],'i')
    cfg=config(n,poses,team,np.random.default_rng(1234),4)
    print('ready',gpu.memory())
    for j in range(3):
        start=time.perf_counter()
        results,trace,noise=net.rollout(cfg,124306+j,greedy=not j,debug=True)
        print('run',j,round(time.perf_counter()-start,4),'games',n,
              'orders',results[:,:,4].sum(0).mean(),'active',(results[:,:,0]>=0).mean(),'jams',results[:,:,7].sum(0).mean())
        if not j:
            from dynamics import step
            for i in range(min(16,n)):
                z=(*cfg[i,1:3],1,1,(23,23),())
                for t in range(400):
                    row=trace[t,i]
                    assert tuple(row[:4])==tuple(z[:4]) and tuple(row[4:6])==tuple(z[4][k.pots.index(c)]for c in geo[3:5]),(i,t,z,row)
                    a,b=row[6:8]
                    if cfg[i,0]:
                        rev=(z[1],z[0],z[3],z[2],z[4],z[5])
                        u,r=step(k,rev,b,a);z=(u[1],u[0],u[3],u[2],u[4],u[5])
                    else:z,r=step(k,z,a,b)
                    assert r==results[t,i,4]
            print('local step check OK')
    net.close()
