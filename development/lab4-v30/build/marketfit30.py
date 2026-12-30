"""Fit an action-conditioned advantage estimator on matched continuation differences."""
from piergpu30 import Multiply,gpu,time,math,HOME,P,memo,read,sha,save,budget,np,tr
import argparse
from pathlib import Path
DIMS=1344
SIZES=((DIMS,128),(128,),(128,64),(64,),(64,96),(96,))
LENGTH=sum(math.prod(q)for q in SIZES)
def split(data):
    pos=0;z={}
    for k,s in zip('AaBbCc',SIZES):
        z[k]=data[pos:pos+math.prod(s)].reshape(s)
        pos+=math.prod(s)
    return z
def source():
    txt=(P/'piergrad30.cu').read_text()
    aux=txt[txt.index('extern "C" __global__ void learn_activate'):txt.index('extern "C" __global__ void learn_gradient')]
    return aux.replace('d==32','d==96')+txt[txt.index('extern "C" __global__ void learn_deriv'):]+r'''
extern "C" __global__ void recall(const int*index,const signed char*state,float*out,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n*1344)out[j]=state[index[j/1344]*1344+j%1344]*(1.f/64.f);
}
extern "C" __global__ void diff(const int*index,const float*truth,const float*response,float*dy,int n,float cap,float tail){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;

    const float*data=truth+index[i]*104;float*d=dy+96*i;const float*v=response+i*96;
    float t=data[1];int ref=int(data[2]);
    for(int j=0;j<96;j++)d[j]=0;
    for(int j=0;j<24;j++){
        if(data[8+j]<-7.f)continue;
        float early=data[32+j],late=data[56+j],sale=data[80+j],mean=data[8+j];
        float paired=.55f*mean+.08f*early+.37f*late;
        if(t+tail>=400.f){
            float gain=fminf(1.f,.47f+(.53f*(t+tail-400.f)/tail));
            paired=(1.f-gain)*paired+gain*sale;
            if(t>=390.f)paired=sale;
        }
        float y[4]={paired,fmaxf(paired,0.f),fminf(paired,0.f),early};
        for(int k=0;k<4;k++){
            int u=k*24+j;
            float error=v[u]-y[k]*6.f;
            float h=k==0?1.f:k==3?.15f:.39f;
            d[u]=h*(ref==j?.75f:1.f)*fmaxf(-cap,fminf(cap,error))/n;
        }
    }
}
'''
def model_read(path):
    with np.load(path)as z:return tr.joined(z[k]for k in 'AaBbCc')
def input_data(folder,batches):
    root=HOME/'teaching'/'market'/folder
    corpus=info=None;digest={};steps=0
    for j in batches:
        f=root/f'pack{j}.npz';ref=read(f.with_suffix('.json'))
        assert ref['digest']==sha(f)and ref['batch']==j
        digest[str(j)]=ref['digest']
        steps+=ref['steps']
        with np.load(f)as v:
            if corpus is None:
                size=len(v['x']);n=len(batches)*size
                corpus=np.empty((n,DIMS),'i1')
                info=np.empty((n,104),'f')
                sig=ref['stamp'];horizon=ref['config']['horizon']
            assert sig==ref['stamp']and horizon==ref['config']['horizon']
            ix=batches.index(j)*size
            corpus[ix:ix+size]=v['x'];info[ix:ix+size]=v['y']
    return corpus,info,dict(digest=digest,steps=steps,horizon=horizon,stamp=sig)
class Fit:
    def __init__(self,x,y,rng,batch):
        self.refs=[]
        self.ctx=gpu.init();self.mm=Multiply();self.mod=gpu.jit(source())
        for fn in ('learn_activate','learn_bias','learn_deriv','learn_opt','learn_norm','recall','diff'):
            setattr(self,fn,gpu.bind(self.mod,fn))
        def mem(count,source=None):
            obj=gpu.Storage(int(count)*4,source)
            self.refs.append(obj)
            if source is None:obj.zero()
            return obj
        self.state=mem(x.nbytes//4,x);self.label=mem(y.size,y)
        initial=[]
        for i,s in enumerate(SIZES):
            a=np.zeros(s,'f')if len(s)==1 else (rng.normal(size=s)*(1.17 if i<4 else .20)/math.sqrt(s[0])).astype('f')
            initial.append(a.ravel())
        init=np.concatenate(initial)
        self.p=mem(LENGTH,init);self.ema=mem(LENGTH,init)
        self.raw=mem(LENGTH);self.mu=mem(LENGTH);self.nu=mem(LENGTH)
        self.select=mem(batch);self.norm=mem(1)
        self.dims=(DIMS,128,64,96)
        self.x=[mem(batch*d)for d in self.dims]
        self.delta=[None]+[mem(batch*d)for d in self.dims[1:]]
        self.j=0
        starts=np.cumsum([0]+[math.prod(q)for q in SIZES])
        self.current=[self.p.offset(4*int(k))for k in starts[:-1]]
        self.grad=[self.raw.offset(4*int(k))for k in starts[:-1]]
    def close(self):
        for z in self.refs:z.close()
        self.mm.close();gpu.close(self.mod)
    def step(self,pick,rate,clip,tail):
        n=len(pick);self.select.set(pick)
        self.recall(n*DIMS,self.select,self.state,self.x[0],n,block=256)
        for r,(k,d)in enumerate(zip(self.dims,self.dims[1:])):
            self.mm.gemm(self.x[r],self.current[2*r],self.x[r+1],n,d,k)
            self.learn_activate(n*d,self.x[r+1],self.current[2*r+1],n,d,block=256)
        self.diff(n,self.select,self.label,self.x[3],self.delta[3],n,float(clip),float(tail),block=128)
        for r in (2,1,0):
            k,d=self.dims[r:r+2]
            self.mm.gemm(self.x[r],self.delta[r+1],self.grad[r*2],k,d,n,ta=1)
            self.learn_bias(d,self.grad[r*2+1],self.delta[r+1],n,d,block=128)
            if r:
                self.mm.gemm(self.delta[r+1],self.current[r*2],self.delta[r],n,k,d,tb=1)
                self.learn_deriv(n*k,self.delta[r],self.x[r],n*k,block=256)
        self.norm.zero();self.learn_norm(LENGTH,self.raw,self.norm,LENGTH,block=256)
        self.j+=1
        lr=rate*(1.-.999**self.j)**.5/(1.-.9**self.j)
        self.learn_opt(LENGTH,self.p,self.raw,self.mu,self.nu,self.norm,self.ema,float(lr),float(max(.012,1./self.j)),float(rate*.001),1.2,LENGTH,block=256)
    def parameters(self):return self.ema.get(np.empty(LENGTH,'f'))
def predict(p,x):
    A,a,B,b,C,c=split(p).values()
    return (np.tanh(np.tanh(x@A+a)@B+b)@C+c)/6.
def validate(p,x,y,limit):
    out=predict(p,x)
    diff=y[:,8:32];label=np.where(y[:,1:2]+limit>=400,y[:,80:104],.55*diff+.08*y[:,32:56]+.37*y[:,56:80])
    score=.75*out[:,:24]+.25*(out[:,24:48]+out[:,48:72])
    coeffs=[]
    old=y[:,2].astype(int);idx=np.arange(len(x))
    score[diff<-7]=-5.
    score-=score[idx,old,None];best=score.argmax(1)
    for threshold in (.0,.009,.018,.032,.055):
        use=score[idx,best]>threshold
        delta=label[idx,best]
        x0=delta[use];coeffs.append([int(len(x0)),round(float(x0.mean()),5)if len(x0)else 0,round(float(x0.sum()),3)])
    return coeffs
def run(cfg):
    budget(cfg.guard)
    root=HOME/'nets'/cfg.name;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'current.json').is_file()
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    x,y,info=input_data(cfg.folder,list(range(cfg.batches)))
    n=(cfg.batches-cfg.hold)*len(x)//cfg.batches
    xx=x[n:].astype('f')*.015625;yy=y[n:].copy()
    net=Fit(x[:n],y[:n],rng,cfg.mb)
    del x,y
    record=dict(config=vars(cfg),data=info,source=memo([Path(__file__),P/'cuda30.py',P/'piergrad30.cu',P/'piergpu30.py']),checkpoints={},evaluation=[])
    print('cases',n,'validation',len(xx),flush=True)
    for j in range(1,cfg.epochs+1):
        if j%5==0:budget(cfg.reserve)
        order=rng.permutation(n).astype('i')
        rate=cfg.lr*(.16+.84*(.5+.5*math.cos(math.pi*(j-1)/cfg.epochs)))
        for a in range(0,n,cfg.mb):
            sel=order[a:a+cfg.mb]
            if len(sel)>32:net.step(sel,rate,cfg.cap,info['horizon'])
        if j in (1,3,6,10,15,21,28,36,48,60)or j==cfg.epochs:
            p=net.parameters();assert np.isfinite(p).all()
            score=validate(p,xx,yy,info['horizon'])
            file=root/f'net{j}.npz'
            np.savez_compressed(file,**split(p))
            record['checkpoints'][str(j)]=sha(file);record['evaluation'].append([j,score])
            record['seconds']=round(time.perf_counter()-start,2)
            save(root/'current.json',record)
            if j==cfg.epochs:save(root/'done.json',record)
            print(cfg.name,j,score,record['seconds'],flush=True)
    net.close()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');a.add_argument('name')
    for k,v in dict(batches=60,hold=6,epochs=36,mb=1024,seed=428511,lr=.00143,cap=1.5,guard=3170,reserve=1930).items():
        a.add_argument('--'+k,type=type(v),default=v)
    run(a.parse_args())
