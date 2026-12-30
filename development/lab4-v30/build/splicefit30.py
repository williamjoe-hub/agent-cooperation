"""Fit the values of paired task choices, separating first choices and future corrections."""
from piergpu30 import Multiply,gpu,time,math,HOME,P,memo,read,sha,save,budget,np,tr
import argparse
from pathlib import Path
DIMS=1664
SIZES=((DIMS,192),(192,),(192,96),(96,),(96,128),(128,))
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
    return aux.replace('d==32','d==128')+txt[txt.index('extern "C" __global__ void learn_deriv'):]+(P/'splicediff30.cu').read_text()
def model_read(path):
    with np.load(path)as z:return tr.joined(z[k]for k in 'AaBbCc')
def input_data(folder,batches):
    root=HOME/'teaching'/'splice'/folder
    corpus=info=None;digest={};steps=0
    for j in batches:
        f=root/f'part{j}.npz';ref=read(f.with_suffix('.json'))
        assert ref['digest']==sha(f)and ref['index']==j
        digest[str(j)]=ref['digest']
        steps+=ref['steps']
        with np.load(f)as v:
            if corpus is None:
                size=len(v['x']);n=len(batches)*size
                corpus=np.empty((n,DIMS),'i1')
                info=np.empty((n,80),'f')
                sig=ref['cfg'];horizon=ref['cfg']['config']['horizon']
            assert sig==ref['cfg']and horizon==ref['cfg']['config']['horizon']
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
        self.dims=(DIMS,192,96,128)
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

def compare(p,x,y,horizon):
    A,a,B,b,C,c=split(p).values()
    raw=np.tanh(np.tanh(x@A+a)@B+b)@C+c
    q=y[:,8:].reshape(-1,9,8)
    t=y[:,1:2];valid=q[:,:,0]>-30
    gains=.575*q[:,:,0]+.340*q[:,:,1]+.085*q[:,:,2]-.0012*q[:,:,4]-.00055*q[:,:,5]
    r=np.where(t+horizon>=400,np.minimum(1.,.62+.45*(t+horizon-400)/horizon),0.)
    gains+=r*(q[:,:,3]-gains)
    gains-=gains[:,0:1].copy()
    best=np.where(valid,gains,-1e8).max(1)
    scores=(.62*raw[:,:9]+.38*(raw[:,9:18]+raw[:,18:27]))/6.
    scores-=scores[:,0:1].copy()
    rows=np.arange(len(y))
    def evaluate(plain):
        mask=valid if not plain else valid&(np.arange(9)%3==0)
        picks=np.where(mask,scores,-1.e8).argmax(1)
        outcomes=gains[rows,picks]
        answer=[]
        for thresh in (.0,.021,.04,.07):
            use=scores[rows,picks]>thresh
            u=outcomes[use];total=float(u.sum())
            answer.append([int(use.sum()),round(float(u.mean()),5)if len(u)else 0,round(total,3)])
        return answer
    return dict(oracle=round(float(best.mean()),5),one=evaluate(True),pair=evaluate(False))
def run(cfg):
    budget(cfg.guard)
    root=HOME/'nets'/cfg.name;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'current.json').exists()
    begin=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    x,y,info=input_data(cfg.folder,list(range(cfg.batches)))
    n=(cfg.batches-cfg.hold)*len(x)//cfg.batches
    xx=x[n:].astype('f')*.015625;yy=y[n:].copy()
    net=Fit(x[:n],y[:n],rng,cfg.mb)
    steps=len(y);orders=y[::info['stamp']['config']['forks'],3].tolist()
    del x,y
    record=dict(config=vars(cfg),training=info,source=memo([Path(__file__),P/'splicediff30.cu',P/'cuda30.py',P/'piergrad30.cu',P/'piergpu30.py']),
                checkpoints={},evaluation=[],samples=steps,orders=orders)
    print('events',n,'validation',len(xx),'joint steps',info['steps'],'mean training orders',round(np.mean(orders),4),flush=True)
    try:
        for j in range(1,cfg.epochs+1):
            if j%4==0:budget(cfg.reserve)
            picks=rng.permutation(n).astype('i')
            rate=cfg.lr*(.16+.84*(.5+.5*math.cos(math.pi*(j-1)/cfg.epochs)))
            for a in range(0,n,cfg.mb):
                sel=picks[a:a+cfg.mb]
                if len(sel)>=64:net.step(sel,rate,cfg.cap,info['horizon'])
            if j in (1,3,6,10,15,21,28,36,48,60)or j==cfg.epochs:
                p=net.parameters();assert np.isfinite(p).all()
                score=compare(p,xx,yy,info['horizon'])
                path=root/f'net{j}.npz';np.savez_compressed(path,**split(p))
                record['checkpoints'][str(j)]=sha(path);record['evaluation'].append([j,score])
                record['seconds']=round(time.perf_counter()-begin,2)
                save(root/'current.json',record)
                if j==cfg.epochs:save(root/'done.json',record)
                print(cfg.name,j,'single',score['one'][1],'pair',score['pair'],'elapsed',record['seconds'],flush=True)
    finally:net.close()
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('folder');q.add_argument('name')
    for key,value in dict(batches=108,hold=5,epochs=36,mb=1536,seed=263151,lr=.00134,cap=2.35,guard=4150,reserve=2540).items():
        q.add_argument('--'+key,default=value,type=type(value))
    run(q.parse_args())

