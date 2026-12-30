"""Learn a two-time-scale episode belief from completed training games only."""
from setup30 import *
import atlasmake30 as cat
from pierboard30 import layout,locate,allowed
import ctypes as ct,collections,zlib,argparse
bridge=ct.CDLL(str(P/'almanacdata30.dll'))
U,I=ct.c_void_p,ct.c_int
bridge.teacher30.argtypes=[U,I,U,U,U,U,U];bridge.teacher30.restype=I
bridge.smooth30.argtypes=[U,I,I];bridge.smooth30.restype=None
def kernel(g,f,idx):
    with np.load(f,allow_pickle=False)as z:
        poses=np.ascontiguousarray(np.c_[z['pair'][idx],z['config'][idx,0]],'i')
        turns=np.ascontiguousarray(z['data'][idx],'u1')
        actual=z['orders'][idx].astype('i')
    n=len(poses)
    x=np.empty((n,400,256),'f');y=np.empty((n,400,8),'i2');o=np.empty(n,'i')
    res=bridge.teacher30(g.ctypes.data,n,poses.ctypes.data,turns.ctypes.data,x.ctypes.data,y.ctypes.data,o.ctypes.data)
    assert not res and np.all(o==actual),(res,f.name,np.sum(o!=actual),np.mean(o),np.mean(actual))
    return x,y
def source(files,novel):
    for m in [9,7,6]:
        f=HOME/'teaching'/(f'board{m}_934725.npz'if m!=6 else 'wheel_6.npz')
        meta=read(f.with_suffix('.json'))
        assert sha(f)==meta['archive']
        if m!=6:assert all(allowed(m,name) and sha(locate(m,name))==value for name,value in meta['peers'].items())
        files.append(f)
        yield m,f,public()[m]
    if novel:
        for m in sorted(cat.catalogue()):
            if m%5 not in (0,1,2,4):continue
            f=cat.DIR/f'{m}.npz'
            if not f.exists():continue
            info=read(f.with_suffix('.json'))
            assert sha(f)==info['archive'] and info['map']==cat.nc.terrain(m)['map_hash']
            files.append(f)
            yield m,f,cat.nc.terrain(m)
def chunks(cfg):
    rng=np.random.default_rng(cfg.seed)
    files=[];train=[];validation=[]
    for j,(m,f,board)in enumerate(source(files,cfg.novel)):
        if j%12==0:budget(cfg.reserve)
        k,obj,g=layout(board)
        with np.load(f) as z:
            peer=z['config'][:,1].astype('i')
        # Do not mix the same public training partner across train/validation.
        test=peer%11==3 if m<10 else np.full(len(peer),j%13==3)
        for valid in (True,False):
            if not (test==valid).any():continue
            idx=np.flatnonzero(test==valid)
            rng.shuffle(idx);n=cfg.public if m<10 else cfg.permap
            n=min(n//6+2 if valid and m<10 else n,len(idx))
            dest=validation if valid else train
            for offset in range(0,n,cfg.batch):
                sub=idx[offset:min(offset+cfg.batch,n)]
                x,y=kernel(g,f,sub)
                compact=np.rint(64*x).astype('i1')
                assert np.max(np.abs(compact/64.-x))<=.008
                dest.append((m,len(sub),zlib.compress(compact.tobytes(),1),y.astype('u1')))
        if j%24==0:print(m,j,len(train),len(validation),'train MiB',round(sum(len(v[2])for v in train)/2**20,1),flush=True)
    return files,train,validation
def model(seed):
    rng=np.random.default_rng(seed)
    def init(k,l):return (rng.normal(size=(k,l))*np.sqrt(1.76/k)).astype('f')
    return dict(A=init(256,128),a=np.zeros(128,'f'),B=init(128,64),b=np.zeros(64,'f'),
        C=init(192,96),c=np.zeros(96,'f'),D=init(96,64),d=np.zeros(64,'f'))
limits=[0,6,19,32,40,48,54,60,64]
def analyze(p,example,rate=0.,opt=None,base=False):
    m,n,raw,labels=example
    rows=n*400
    x=np.frombuffer(zlib.decompress(raw),'i1').reshape(rows,256).astype('f')*(1/64)
    y=labels.reshape(rows,8)
    h=np.tanh(x@p['A']+p['a'])
    u=np.tanh(h@p['B']+p['b'])
    buf=u.copy()
    bridge.smooth30(buf.ctypes.data,n,0)
    if base:buf.fill(0)
    v=np.concatenate((h,buf),axis=1)
    w=np.tanh(v@p['C']+p['c'])
    pred=w@p['D']+p['d']
    stats=[]
    idx=np.arange(rows)
    for j,(start,end,weight)in enumerate(zip(limits,limits[1:],(1.,.82,.38,.51,.23,.53,.26,.24))):
        f=pred[:,start:end];truth=y[:,j]
        assert truth.max()<end-start
        f-=f.max(1,keepdims=True);np.exp(f,out=f);f/=f.sum(1,keepdims=True)
        if not rate:
            stats.extend([float(-np.log(np.maximum(1.e-12,f[idx,truth])).mean()),float((np.argmax(f,1)==truth).mean())])
        f[idx,truth]-=1.;f*=weight/rows
    if not rate:return np.array(stats)
    grad={}
    grad['D']=w.T@pred;grad['d']=pred.sum(0)
    dw=(pred@p['D'].T)*(1.-w*w)
    grad['C']=v.T@dw;grad['c']=dw.sum(0)
    dv=dw@p['C'].T
    du=np.ascontiguousarray(dv[:,128:])
    bridge.smooth30(du.ctypes.data,n,1)
    du*=1-u*u
    grad['B']=h.T@du;grad['b']=du.sum(0)
    dh=(dv[:,:128]+du@p['B'].T)*(1-h*h)
    grad['A']=x.T@dh;grad['a']=dh.sum(0)
    opt[0]+=1;step=opt[0]
    lr=rate*np.sqrt(1-.999**step)/(1.-.90**step)
    norm=min(1.,2.0/np.sqrt(1.e-8+sum(np.square(z).sum()for z in grad.values())))
    for name,g in grad.items():
        mom,var=opt[1][name];a=p[name]
        g*=norm
        mom*=.90;mom+=.10*g;var*=.999;var+=.001*g*g
        a*=.999998;a-=lr*mom/(np.sqrt(var)+1.e-7)
def evaluate(p,items,base=False):
    return np.average([analyze(p,e,base=base)for e in items],axis=0,weights=[e[1]for e in items])
def train(c):
    budget(c.guard);time0=time.perf_counter()
    files,train,dev=chunks(c)
    rng=np.random.default_rng(c.seed+5)
    params=model(c.seed)
    opt=[0,{k:(v*0.,v*0.)for k,v in params.items()}]
    out=HOME/'nets'/c.name;out.mkdir(exist_ok=True)
    record=dict(config=vars(c),train=sum(e[1]for e in train),dev=sum(e[1]for e in dev),teachers=memo(files),code=memo([P/q for q in ('almanacdata30.cpp','almanacdata30.dll','almanac30.h','almanacfit30.py','junctionscene30.h')]),checks=[],checkpoints={})
    print('games',record['train'],record['dev'],flush=True)
    assert not (out/'current.json').exists()
    for t in range(1,c.epochs+1):
        rng.shuffle(train)
        for i,q in enumerate(train):
            if i%85==0:budget(c.reserve)
            analyze(params,q,c.lr*(1.-.82*(t-1)/c.epochs),opt)
        stats=evaluate(params,dev)
        sec=time.perf_counter()-time0
        print('epoch',t,'loss/accuracy move, event, next',stats[:6].round(4).tolist(),'lag',round(stats[7],4),'sec',round(sec,2),flush=True)
        assert np.isfinite(stats).all();entry=dict(epoch=t,quality=stats.tolist(),seconds=sec)
        if t%3==0 or t==c.epochs:
            f=out/f'net{t}.npz';np.savez_compressed(f,**params);record['checkpoints'][str(t)]=sha(f)
        record['checks'].append(entry)
        save(out/'current.json',record)
    save(out/'done.json',record)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    for k,v in dict(epochs=18,lr=.0027,permap=24,public=1540,batch=24,seed=4021249,guard=3150,reserve=1910,novel=1).items():parser.add_argument('--'+k,type=type(v),default=v)
    train(parser.parse_args())

