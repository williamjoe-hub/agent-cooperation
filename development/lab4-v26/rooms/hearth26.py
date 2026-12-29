from fitgate26 import *
from oven26 import extra
from tracker24 import Trace
import sense24
from paired26 import cluster
def extended():
    cached=W/'fit'/'ovenrows.npz'
    if cached.exists():return dict(np.load(cached))
    d=data()
    k=kitchen(initial(public()[9],371))
    bank=sense24.load(SRC/'sense24.npz')
    more=[]
    for kind,n,x in rows():
        if available()<4200:guard(4200)
        for ep,h in enumerate(x):
            i=ep>=len(x)//2
            now=[];r=Trace();s=sense24.Style(bank)
            for t,row in enumerate(h[:TICKS[-1]+1]):
                if t in TICKS:now.append(extra(r,s))
                q=list(map(int,row));stock=tuple((c%82,3 if c<=81 else 5 if c<=163 else 9)for c in q[20:24]if c>0)
                z=(q[i],q[1-i],q[i+2],q[3-i],(q[4],q[5]),stock)
                r.watch(k,z,i,s);s.update(k,z,i);s.sent(q[6])
            more.append(now)
        if len(more)%256==0:print('trace',kind,n,len(more),flush=True)
    d['A']=np.concatenate((d['A'],np.asarray(more,'f')),2)
    d['active']=np.array([a[np.maximum(np.arange(len(TICKS))-1,0)] for a in d['active']])
    np.savez_compressed(cached,**d)
    return d
def fit(folder,cls,base):
    d=extended();X=d['A'];y=d['y'];groups=d['p']
    if base==0:X=X[:,:,:94]
    if base==2:X=np.concatenate((X[:,:,:94],X[:,:,94:100],X[:,:,107:116]),2)
    print('fit',folder,X.shape,Counter(y),flush=True)
    names=sorted(set(map(cluster,groups)));assignment=np.arange(len(names))%6
    ix={k:v for k,v in zip(names,assignment)}
    folds=np.array([ix[cluster(k)]for k in groups])
    cv=np.zeros((*X.shape[:2],5),'f')
    for j in range(6):
        tr=folds!=j;test=~tr
        fit=ensemble(X[tr],y[tr],n=5)
        cv[test]=predict(X[test],fit)
    out=W/'fit'/(folder+'26.npz');p=ensemble(X,y,n=7)
    np.savez_compressed(out,**dict(zip('msAaBbCc',p)))
    pp=predict(X,p)
    assert np.max(abs(proba(get(out),X[12,3])-pp[12,3]))<1.e-5
    np.savez_compressed(W/'fit'/(folder+'_decision.npz'),cv=cv,all=pp)
    print('CV accuracy',((cv.argmax(2)==y[:,None]).mean(0)).round(3))
    for name in cohorts:
        q=cv[d['h']==name]
        print(name,'p(class) @20',q[:,2].mean(0).round(3),'@38',q[:,5].mean(0).round(3))
if __name__=='__main__':
    guard(4200)
    for key,mode in [('hearth',1),('hearthsmall',2)]:
        fit(key,0,mode)
