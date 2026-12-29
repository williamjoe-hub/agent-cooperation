"""Per-prefix observer training with nonoverlapping training and evaluation actors."""
from rollinfo25 import *
from arrival25 import Arrival,predict
EVD=D/'arrival'
STEPS=(6,8,10,12,15,18,22,26,31,38,46,56,72,88,108,136)
def groups(n):
    if n in RULES:return 0,n=='patient'
    if n in BC:return 1,n in ('lake','ocean')
    if n.startswith('pg24_'):return 3,int(n[5:]) in (12,16,18,20)
    if n.startswith('live'):
        v,step=map(int,n[4:].split('-'))
        assert v<60
        return 2,v in (3,6,34,40,43,47)
    ty,j,ck=n.split('-')
    return 4,(ty=='wide' and j=='4')or (ty=='scratch' and j=='2')or (ty=='serve'and j=='1')or (ty=='supply'and j=='0')
def make(m,name,series,upto):
    k=kitchen(initial(public()[m],37631))
    want=set(t for t in STEPS if t<=upto)
    rows=[]
    for j,r in enumerate(series):
        i=j//(len(series)//2)
        f=r[0]
        z=(int(f[i]),int(f[1-i]),1,1,(23,)*len(k.pots),())
        v=Arrival()
        last=4
        for t in range(upto+1):
            v.watch(k,z,i,t,last)
            if t in want:rows.append(v.features(k,z,i,t,m))
            a,b=map(int,r[t,6:8])
            z,y=step(k,z,*((b,a)if i else (a,b)))
            last=a
            assert z[i+2]==r[t,8]and z[3-i]==r[t,9]
    return np.asarray(rows,'f')
def collect(m):
    folder=EVD/f'window{m}';folder.mkdir(parents=True,exist_ok=True)
    names=[p.stem.split('-',1)[1]for p in sorted((R/'studies/probe/base').glob(f'{m}-*.npz'))]
    sig=sha(D/'arrival25.py')
    beg=time.perf_counter()
    for n in names:
        out=folder/(n+'.npz')
        if out.exists():
            with np.load(out,allow_pickle=False)as f:assert str(f['sig'])==sig
            continue
        xx=get('base',m,n)
        x=make(m,n,xx,max(STEPS))
        np.savez_compressed(out,x=x,sig=sig,source=sha(path('base',m,n).with_suffix('.npz')))
    print('matrix',m,len(names),round(time.perf_counter()-beg,2),flush=True)
def dataset(fit,ids):
    items=[];truth=[];keys=[];layout=[];times=[];sig={}
    for m in ids:
        for p in sorted((EVD/f'window{m}').glob('*.npz')):
            name=p.stem
            g,hold=groups(name)
            if fit==hold:continue
            with np.load(p,allow_pickle=False)as f:
                a=f['x'];assert str(f['sig'])==sha(D/'arrival25.py')
            sig[f'{m}-{name}']=sha(p)
            items.append(a)
            truth.extend([g]*len(a));keys.extend([name]*len(a));layout.extend([m]*len(a))
            times.extend(STEPS*(len(a)//len(STEPS)))
    return np.concatenate(items),np.asarray(truth),np.asarray(keys),np.asarray(layout),np.asarray(times),sig
def assess(weights,val):
    x,y,names,m,times,sig=val
    prob=predict(x,weights);pred=prob.argmax(1)
    tab=np.zeros((5,5),int)
    np.add.at(tab,(y,pred),1)
    row=dict(accuracy=float((pred==y).mean()),tab=tab.tolist(),at={})
    for t in (8,12,18,26,38,56,88,136):
        z=prob[times==t];w=y[times==t]
        risky=z[:,2:].sum(1)>.65
        row['at'][t]=[round(float((w==z.argmax(1)).mean()),4)]+[round(float(risky[w==a].mean()),4) for a in range(5)]
    return row
def fit(name,ids,seed,epochs):
    x,y,keys,layout,t,sig=dataset(True,ids);val=dataset(False,ids)
    center=x.mean(0,dtype='d').astype('f');gain=1./np.maximum(x.std(0,dtype='d').astype('f'),.056)
    u=np.clip((x-center)*gain,-4,4)
    sizes=(x.shape[1],72,40,5);rng=np.random.default_rng(seed)
    p=[]
    for n,m in zip(sizes,sizes[1:]):
        p.extend([(rng.standard_normal((n,m))*(.81/n**.5)).astype('f'),np.zeros(m,'f')])
    ax=[np.zeros_like(v)for v in p];bx=[np.zeros_like(v) for v in p]
    labels=np.eye(5,dtype='f')[y]
    sw=np.bincount(y)
    factor=(.20*len(y)/sw[y])**.76
    factor*=np.array([1.25,1.03,1.05,1.,1.])[y]
    it=0;history=[]
    target=EVD/name;target.mkdir(exist_ok=True,parents=True)
    details=dict(seed=seed,epochs=epochs,train=len(x),counts=sw.tolist(),widths=sizes,actors=sig,holdout=val[-1],script=sha(__file__),arrivals=sha(D/'arrival25.py'))
    print('fit',len(x),len(val[0]),sw,flush=True)
    for e in range(epochs):
        perm=rng.permutation(len(y))
        for start in range(0,len(y),512):
            ix=perm[start:start+512];z=u[ix]
            if len(ix)<72:continue
            a=np.tanh(z@p[0]+p[1]);b=np.tanh(a@p[2]+p[3]);v=b@p[4]+p[5]
            out=np.exp(v-v.max(1,keepdims=True));out/=out.sum(1,keepdims=True)
            dc=(out-.982*labels[ix]-.0036)*(factor[ix,None]/len(ix)).astype('f')
            db=(dc@p[4].T)*(1-b*b)
            da=(db@p[2].T)*(1-a*a)
            grad=z.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dc,dc.sum(0)
            it+=1
            lr=.0034*(1-.81*e/epochs)*math.sqrt(1-.999**it)/(1-.9**it)
            for j,(k,m,s,d)in enumerate(zip(p,ax,bx,grad)):
                if j%2==0:d+=.00014*k
                m*=.9;m+=.1*d;s*=.999;s+=.001*d*d;k-=lr*m/(np.sqrt(s)+1e-6)
        if e in (0,2,5,9,14,19,27,39)or e==epochs-1:
            params=(center,gain,*p)
            row=assess(params,val);row['epoch']=e+1
            q=target/f'net{e+1}.npz'
            np.savez_compressed(q,**dict(zip(('center','gain','A','a','B','b','C','c'),params)))
            row['sha']=sha(q);history.append(row)
            save(target/'fit.json',dict(**details,history=history))
            print('held',e+1,round(row['accuracy'],3),row['at'][12],row['at'][38],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['prepare','fit'])
    p.add_argument('ids',nargs='*',type=int,default=list(range(9)))
    p.add_argument('--seed',type=int,default=283191);p.add_argument('--tag',default='east')
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--guard',type=int,default=2800)
    a=p.parse_args()
    if a.kind=='prepare':
        for idx in a.ids:
            guard(a.guard);collect(idx)
    else:
        guard(a.guard)
        fit(a.tag,a.ids,a.seed,a.epochs)
