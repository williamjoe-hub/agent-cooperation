from first26 import *
from compass26 import Compass,TICKS,proba,get
LABEL={'warm':0,'mate0':0,'mate1':0,'example':0,'aurora':1,'mosaic':1,'garden':1,'pg':1,'raw':2,'bc':3,'core':4}
def batches():
    k=kitchen(initial(public()[9],371))
    a=[];labels=[];tags=[];partners=[];epid=[];mask=[]
    for kind,n,x in rows():
        for ep,h in enumerate(x):
            i=ep>=len(x)//2
            now=[];w=Compass()
            for t,row in enumerate(h[:TICKS[-1]+1]):
                q=list(map(int,row));stock=tuple((c%82,3 if c<=81 else 5 if c<=163 else 9)for c in q[20:24]if c>0)
                z=(q[i],q[1-i],q[i+2],q[3-i],(q[4],q[5]),stock)
                w.observe(k,z,i,int(h[t-1,6])if t else 4,t)
                if t in TICKS:now.append(w.features(z,i,t))
            labels.append(LABEL[kind]);tags.append(kind);partners.append(n);epid.append(ep);a.append(now)
            mask.append([int(h[t,18]) for t in TICKS])
    return dict(A=np.asarray(a,'f'),y=np.array(labels),h=np.array(tags),p=np.array(partners),ind=np.array(epid),active=np.array(mask),ticks=np.array(TICKS))
def data():
    f=W/'fit'/'gateprefix.npz'
    if f.exists():return dict(np.load(f))
    f.parent.mkdir(exist_ok=True)
    d=batches()
    np.savez_compressed(f,**d)
    return d
def train(X,y,seed,steps=240,noise=.16):
    r=np.random.default_rng(seed)
    m=X.mean(axis=(0,1));s=1./np.maximum(.03,X.std(axis=(0,1)))
    e=np.clip((X-m)*s,-4.,4.)
    p=[]
    for a,b in ((X.shape[-1],56),(56,24),(24,5)):
        p.extend([(r.normal(size=(a,b))/math.sqrt(a)).astype('f'),np.zeros(b,'f')])
    u=[np.zeros_like(x)for x in p];v=[np.zeros_like(x)for x in p]
    full=np.arange(len(X))
    for step in range(1,steps+1):
        # Random prefixes from each actor to avoid weighting longer episodes more heavily.
        j=r.integers(len(X),size=256);b=r.integers(X.shape[1],size=len(j))
        q=e[j,b].copy();q[r.random(q.shape)<noise]=0.
        h=np.tanh(q@p[0]+p[1]);g=np.tanh(h@p[2]+p[3]);z=g@p[4]+p[5]
        dz=np.exp(z-z.max(1,keepdims=True));dz/=dz.sum(1,keepdims=True)
        dz-=.01;dz[np.arange(len(j)),y[j]]-=.95
        dz/=len(j)
        dv=(dz@p[4].T)*(1.-g*g);dh=(dv@p[2].T)*(1.-h*h)
        grad=(q.T@dh,dh.sum(0),h.T@dv,dv.sum(0),g.T@dz,dz.sum(0))
        lr=.0055*(1.-.7*step/steps)*math.sqrt(1.-.999**step)/(1.-.9**step)
        for i,w in enumerate(grad):
            u[i]*=.9;u[i]+=.1*w;v[i]*=.999;v[i]+=.001*w*w
            p[i]-=lr*u[i]/(np.sqrt(v[i])+1.e-7)
    return [m,s]+p
def ensemble(X,y,seed=4737125,n=6):
    r=np.random.default_rng(seed)
    members=[]
    for j in range(n):
        ii=r.choice(len(X),size=int(.9*len(X)),replace=False)
        members.append(train(X[ii],y[ii],seed+31345*j,steps=200+j*16,noise=.08+.03*(j%4)))
    return tuple(np.stack(q)for q in zip(*members))
def predict(X,p):
    m,s,A,a,B,b,C,c=p
    v=np.clip((X.reshape(-1,X.shape[-1])-m[:,None,:])*s[:,None,:],-4.,4.)
    h=np.tanh(v@A+a[:,None,:]);g=np.tanh(h@B+b[:,None,:]);z=g@C+c[:,None,:]
    d=np.exp(z-z.max(2,keepdims=True));d/=d.sum(2,keepdims=True)
    return d.mean(0).reshape(len(X),-1,5)
def fit():
    guard(3600)
    d=data();X=d['A'];y=d['y'];groups=d['p']
    print(X.shape,Counter(y))
    names=sorted(set(groups));assignment=np.arange(len(names))%6
    ix={k:v for k,v in zip(names,assignment)}
    folds=np.array([ix[k]for k in groups])
    cv=np.zeros((*X.shape[:2],5),'f')
    for j in range(6):
        tr=folds!=j;test=~tr
        fit=ensemble(X[tr],y[tr],n=5)
        cv[test]=predict(X[test],fit)
    out=W/'fit'/'gate26.npz';p=ensemble(X,y,n=7)
    np.savez_compressed(out,**dict(zip('msAaBbCc',p)))
    pp=predict(X,p)
    assert np.max(abs(proba(get(out),X[12,3])-pp[12,3]))<1.e-5
    np.savez_compressed(W/'fit/decision.npz',cv=cv,all=pp)
    print('CV accuracy',((cv.argmax(2)==y[:,None]).mean(0)).round(3))
    for name in cohorts:
        q=cv[d['h']==name]
        print(name,'p(active) @t',TICKS,q[:,:,0].mean(0).round(3),'p(class) @38',q[:,5].mean(0).round(3))
if __name__=='__main__':fit()

