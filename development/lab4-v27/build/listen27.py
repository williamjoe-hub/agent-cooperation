"""Calibrate the observer for a broader range of partner skill. No episode is used at inference."""
from observe27 import *
MAPS=[1,3,4,5,6,7,9]
def label(name):
    if name in ['balanced','delivery','patient']:return 0
    if name in BC:return 1
    if name.startswith('live'):return 2
    if name.startswith('pg'):return 3
    return 4
def trainable(name):
    return (name not in ('plum','orchid','tulip','pg24_12','pg24_16','pg24_18','pg24_20','scratch-2-64','wide-4-104') and
            (not name.startswith('live') or int(name[4:].split('-')[0]) in (0,1,2,3,4,5,6,49,50,51,54,40,41,42,43)))
def ordinary(m):
    d=openfile(m);ids=np.array([trainable(n)for n in d['peer']])
    y=np.array([label(n) for n in d['peer']])
    return d['x'][ids].reshape(-1,93),y[ids].repeat(8)
def old(m):
    d=dict(np.load(D/'signals'/f'set{m}.npz'))
    sel=read(D/'signals'/f'set{m}.json')['episodes']
    ids=np.array([trainable(name)for s,name,*etc in sel])[d['index'][:,1]]
    return d['x'][ids],d['index'][ids,4]
def fit(x,y):
    g=np.random.default_rng(4527195)
    center=x.mean(0);gain=1/np.maximum(x.std(0),.025)
    u=np.clip((x-center)*gain,-4,4)
    params=[]
    for a,b in [(len(center),64),(64,32),(32,5)]:
        params.extend([(g.normal(size=(a,b))/np.sqrt(a)).astype('f'),np.zeros(b,'f')])
    mm=[np.zeros_like(v)for v in params];ss=[v.copy()for v in mm]
    step=0;history=[]
    for k in range(32):
        alpha=.0031*(1.-.86*k/32)
        order=g.permutation(len(x));acc=0
        for j in range(0,len(u),256):
            ix=order[j:j+256];v=u[ix].copy()
            v[g.random(v.shape)<.099]=0.
            v+=g.normal(0,.035,v.shape).astype('f')
            r=np.tanh(v@params[0]+params[1]);s=np.tanh(r@params[2]+params[3])
            t=s@params[4]+params[5];a=np.exp(t-t.max(axis=1,keepdims=True));z=a/a.sum(1,keepdims=True)
            target=y[ix];acc+=np.sum(z.argmax(1)==target)
            z[np.arange(len(ix)),target]-=.974
            z-=.026/5
            z*=np.take([2.9,3.1,1.,1.48,1.5],target)[:,None]/len(ix)
            ds=(z@params[4].T)*(1-s*s);dr=(ds@params[2].T)*(1-r*r)
            grad=[v.T@dr,dr.sum(0),r.T@ds,ds.sum(0),s.T@z,z.sum(0)]
            step+=1
            for w,mu,sq,a1 in zip(params,mm,ss,grad):
                mu*=.9;mu+=.1*a1;sq*=.999;sq+=.001*a1*a1
                w-=alpha*np.sqrt(1-.999**step)/(1-.9**step)*mu/(np.sqrt(sq)+.00001)
        history.append(round(float(acc/len(u)),5))
    return (center,gain,*params),history

def learn():
    data=[fn(m) for fn in (ordinary,old)for m in MAPS]
    x,y=(np.concatenate(xs,axis=0) for xs in zip(*data))
    p,curve=fit(x,y)
    model=D27/'listen27.npz'
    np.savez_compressed(model,**dict(zip(('center','gain','A','a','B','b','C','c'),p)))
    meta=dict(script=sha(__file__),model=sha(model),count=len(x),target=np.bincount(y).tolist(),curve=curve,
              input={m:[sha(OUT/f'prefix_{m}_chalk.npz'),sha(D/'signals'/f'set{m}.npz')] for m in MAPS})
    save(model.with_suffix('.json'),meta)
    print('training',len(y),curve[-1],flush=True)
def report():
    p=bank(D27/'listen27.npz')
    table=[]
    for m in MAPS:
        d=openfile(m)
        who=d['peer']
        ids=np.array([not trainable(n)for n in who])
        y=np.array([label(n) for n in who])
        z=predict(d['x'],p)
        table.append((d['q'][ids],z[ids],y[ids]))
    a,b,c=(np.concatenate(ix) for ix in zip(*table))
    for i,t in enumerate(TICKS):
        print(t,*(str(int((q.argmax(-1)[:,i]==c).sum()))+'/'+str(len(c)) for q in (a,b)), *(np.round(q[c==2,i,2].mean(),3)for q in (a,b)),flush=True)
if __name__=='__main__':
    guard(3580)
    learn()
    report()
