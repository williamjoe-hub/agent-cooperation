"""Feature replay and grouped out-of-sample verification for the response selector."""
from lab24 import *
from fitstyle24 import stream,style
from dynamics import initial
from core import kitchen
from types import SimpleNamespace
import sense24, tracker24, specialist24, beacon24
from panelbench24 import classes
import argparse
def label(tag,name):
    if tag=='actors' or name.startswith(('scratch-','wide-','supply-','serve-')):return 5
    if tag=='outside':return 0 if classes(name)==7 else classes(name)-2
    return style(name)
def dev(tag,name):
    return tag=='outside' or (tag=='expanded' and name.startswith(('pg24_16','pg24_17','scratch-2','wide-4','supply-1','serve-1')))
def extract(job):
    m,tag,n=job
    path=D/'features/beacon'/f'{tag}_{m}.npz'
    if path.is_file():return
    k=kitchen(initial(public()[m],0))
    bank=sense24.load(D/'sense24.npz')
    features=[];valid=[]
    for p in sorted((D/'records'/tag).glob(f'{m}_*.npz')):
        name=p.stem.split('_',1)[1]
        category=label(tag,name);test=dev(tag,name)
        with np.load(p,allow_pickle=False)as f:tapes=f['z']
        for i,rows in enumerate(tapes):
            for j,tape in enumerate(rows[:n] if category else rows[:2*n]):
                s=sense24.Style(bank);r=tracker24.Trace();w=specialist24.Record()
                e=SimpleNamespace(k=k,root24=D,role=i,sense24=s,track24=r)
                for t,(z,b)in enumerate(stream(tape,i,len(k.pots))):
                    r.watch(k,z,i,s);s.update(k,z,i)
                    if t>3:w.observe(e,m)
                    if t in (9,13,17,21,26,32,39,50,62,78,95,118,152,178,202,267,321,378):
                        features.append([m,i,j,category,t,*beacon24.inputs(k,s,r,w)]);valid.append(test)
                    s.sent(b)
    if features:
        np.savez(path,features=np.array(features,'f'),valid=np.array(valid,bool))
        print(m,tag,len(features),sum(valid),flush=True)
def groups():
    a=[];b=[]
    for p in sorted((D/'features/beacon').glob('*.npz')):
        with np.load(p,allow_pickle=False)as f:d=f['features'];v=f['valid']
        if np.any(v):b.append(d[v])
        if np.any(~v):a.append(d[~v])
    return np.concatenate(a),np.concatenate(b)
def fit():
    import fitprofile24 as fp
    a,b=groups();nets=[];weights={}
    # All fitting and normalization happens on development actors only.
    for g,ind in enumerate(([0,1,4,5,6,7,9],[0,1,4,5,6,7],[0,1,5,7,9])):
        d=a[np.isin(a[:,0],ind)]
        net=fp.train(d);nets.append(net)
        for name,tensor in zip('AaBbCc',net):weights[str(g)+name]=tensor
        print('fit',g,d.shape,flush=True)
    p=D/'beacon24.npz';np.savez(p,**weights)
    x=b[:,5:];t=b[:,3].astype(int)
    predictions=[]
    for A,aa,B,bb,C,cc in nets:
        logits=np.maximum(0,np.maximum(0,x@A+aa)@B+bb)@C+cc
        y=np.exp(logits-logits.max(axis=1,keepdims=True))
        predictions.append(y/y.sum(axis=1,keepdims=True))
    pred=np.mean(predictions,0)
    np.savez(D/'features/beacon_dev.npz',rows=b[:,:5],pred=pred)
    rep={}
    for k in (10,17,26,39,62,95,152,202):
        w=(b[:,4]>=k-1)&(b[:,4]<=k+1)
        y=pred.argmax(1)
        c=np.bincount(t[w]*6+y[w],minlength=36).reshape(6,6)
        print(k,round(float((t[w]==y[w]).mean()),3),c.tolist(),flush=True)
        rep[k]=c.tolist()
    save(D/'beacon24.json',dict(code=sha(__file__),ntrain=len(a),ntest=len(b),summary=rep,model=sha(p)))
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--workers',type=int,default=2)
    q.add_argument('--fit',action='store_true')
    c=q.parse_args()
    if not c.fit:
        (D/'features/beacon').mkdir(exist_ok=True,parents=True)
        todo=[(m,t,5 if t in ('outside','expanded')else 4) for m in (0,7,4,6,1,5,9)for t in ('expanded','actors','base','style','outside')]
        with ProcessPoolExecutor(c.workers)as pool:list(pool.map(extract,todo))
    fit()
