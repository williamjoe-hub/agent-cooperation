"""Learn relative outcomes for paired branches. Validation folds hold out entire layouts."""
from setup30 import *
import argparse,collections
ROOT=HOME/'teaching/shoals'
def dataset(setname,family,source):
    maps=[];xs=[];ys=[];meta=[];checks={}
    root=ROOT/(setname+'_vectors')
    for f in sorted(root.glob("*.json")):
        m=int(f.stem)
        if m%5!=family:continue
        if source=='old'and m>20000 or source=='extra'and m<20000:continue
        rec=read(f);raw=f.with_suffix('.npz')
        assert sha(raw)==rec['sha']
        with np.load(raw)as d:
            xs.append(d['X']);ys.append(d['Y']);meta.append(d['meta'])
            maps.extend([m]*len(ys[-1]));checks[m]=rec['sha']
    return np.array(maps),np.vstack(xs),np.vstack(ys).astype('f'),np.vstack(meta),checks

def predict(x,w):
    u=np.clip((x-w['mean'])*w['std'],-3,3)
    if 'B'not in w:return u@w['A']+w['a']
    u=np.tanh(u@w['A']+w['a'])
    if 'C'in w:u=np.tanh(u@w['B']+w['b']);return u@w['C']+w['c']
    return u@w['B']+w['b']

def fit(x,y,cfg,rng):
    n,k=x.shape;d=y.shape[1]
    w={'mean':x.mean(0),'std':1./np.maximum(x.std(0),.006)}
    x=np.clip((x-w['mean'])*w['std'],-3,3)
    y=y-y.mean(1,keepdims=True)
    if cfg.huber>0:y=np.clip(y,-cfg.huber,cfg.huber)
    if cfg.hidden==0:
        w['A']=np.linalg.solve(x.T@x+np.eye(k,dtype='f')*(n*cfg.penalty),x.T@(y-y.mean(0)))
        w['a']=y.mean(0)
        return w
    for key,l,r in zip('ABC',(k,cfg.hidden,max(8,cfg.hidden//2)),(cfg.hidden,max(8,cfg.hidden//2),d)):
        w[key]=rng.normal(0,(.124 if key=='C'else .82)/(l**.5),(l,r)).astype('f')
        w[key.lower()]=np.zeros(r,'f')
    w['c']=y.mean(0)
    m={key:np.zeros_like(w[key])for key in 'AaBbCc'}
    v={key:np.zeros_like(w[key])for key in m}
    j=0
    for ep in range(cfg.epochs):
        batch=rng.permutation(n)
        for start in range(0,n,cfg.batch):
            b=batch[start:start+cfg.batch]
            l=x[b];j+=1
            if cfg.drop:l=l*(rng.random(l.shape,dtype='f')>=cfg.drop)/(1.-cfg.drop)
            h=np.tanh(l@w['A']+w['a'])
            t=np.tanh(h@w['B']+w['b'])
            out=t@w['C']+w['c']
            r=(out-y[b])/len(l);r-=r.mean(1,keepdims=True)
            g={'C':t.T@r,'c':r.sum(0)};r=(r@w['C'].T)*(1-t*t)
            g.update(B=h.T@r,b=r.sum(0));r=(r@w['B'].T)*(1-h*h)
            g.update(A=l.T@r,a=r.sum(0))
            rate=cfg.lr*(1-.7*ep/cfg.epochs)*(1-.999**j)**.5/(1-.9**j)
            for key in m:
                a=g[key]+cfg.decay*w[key]
                m[key]+=.10*(a-m[key]);v[key]+=.001*(a*a-v[key])
                w[key]-=rate*m[key]/(np.sqrt(v[key])+1e-7)
    return w

def evaluate(maps,y,p,idx,gate=0.):
    y=y[idx];p=p[idx];maps=maps[idx]
    best=p.argmax(1);q=np.arange(len(best))
    opt=np.where(p[q,best]-p[:,-1]>gate,best,p.shape[1]-1)
    results=y[q,opt]
    values=results-y[:,-1]
    b=np.array([values[maps==m].mean()for m in np.unique(maps)])
    print(len(maps),'maps',len(b),'static',np.round(y.mean(0),3),'policy',round(float(results.mean()),4),
          'vs last %+.4f +/-%0.4f'%(b.mean(),b.std()/np.sqrt(len(b))),'select',np.bincount(opt,minlength=y.shape[1]),
          'zero',int(np.sum(results==0)-np.sum(y[:,-1]==0)),flush=True)

def train(cfg):
    rng=np.random.default_rng(cfg.seed)
    for family in cfg.families:
        m,x,y,aux,checks=dataset(cfg.set,family,cfg.source)
        unique=rng.permutation(np.unique(m))
        print(cfg.name,family,len(unique),flush=True)
        if cfg.folds:
            scores=np.zeros_like(y)
            for split in range(cfg.folds):
                if cfg.source=='shift':
                    if split:break
                    test=m>20000
                else:test=np.isin(m,unique[split::cfg.folds])
                assert test.any() and (~test).any()
                nets=[fit(x[~test],y[~test],cfg,rng) for _ in range(cfg.size)]
                scores[test]=np.mean([predict(x[test],net)for net in nets],axis=0)
            mask=m>20000 if cfg.source=='shift'else m>0
            for valid in [mask,mask&(aux[:,2]<=96),mask&(aux[:,2]>96)]:
                if valid.any():evaluate(m,y,scores,valid,cfg.gate)
        if cfg.save:
            assert cfg.source!='shift'
            loc=HOME/'nets'/'shore'/cfg.name
            loc.mkdir(parents=True,exist_ok=True)
            dest=loc/f'{family}.npz'
            assert not dest.exists()
            nets=[fit(x,y,cfg,rng)for _ in range(cfg.size)]
            np.savez_compressed(dest,**{k:np.stack([w[k] for w in nets])for k in nets[0]})
            save(dest.with_suffix('.json'),dict(sha=sha(dest),cfg=vars(cfg),data=checks,code=memo([P/'shoalview30.py',Path(__file__)])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    for k,d in dict(set='reeflearn',source='all',guard=2530,folds=5,size=4,seed=935,hidden=48,penalty=6.,huber=2.4,gate=.0,drop=.22,batch=192,epochs=5,lr=.0026,decay=.0004).items():
        p.add_argument('--'+k,type=type(d),default=d)
    p.add_argument('--save',action='store_true');p.add_argument('--families',nargs='+',type=int,default=(4,2))
    cfg=p.parse_args();budget(cfg.guard)
    train(cfg)

