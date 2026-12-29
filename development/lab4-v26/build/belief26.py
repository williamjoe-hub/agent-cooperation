from lab25 import *
from rollinfo25 import get,path
from anchor26 import names as testing
from coastbase26 import names as learning
from coastmates25 import make,terrain
from dynamics import initial,encode,step
from core import kitchen
from track25 import Track
from tell26 import Tell,TIMES,predict,bank
def points(j):
    m=make(j);train=j<24
    src='wat_train' if train else 'wat'
    names=learning(j)if train else testing(j)
    targets=[2,2,2,0,1,1] if train else [2,2,2,0,0,0,1]
    keys=[path('base',m,s,src) for s in names]
    if not all(p.exists() for p in keys):return
    target=D/'tell'/f'views{j}.npz'
    osig=hashlib.sha256(json.dumps([sha(__file__),sha(D/'tell26.py')]+[sha(q)for p in keys for q in (p,p.with_suffix('.npz'))]).encode()).hexdigest()
    if target.exists():
        with np.load(target,allow_pickle=False)as a:
            if a['signature'].item()==osig:return a['x'],a['ids']
    print('features',j,flush=True)
    spec=terrain(m);k=kitchen(initial(spec,38))
    x=[];row=[]
    for s, (name,typ) in enumerate(zip(names,targets)):
        tr=get('base',m,name,src)
        for b,game in enumerate(tr):
            i=int(b>=len(tr)//2);w=Track();v=Tell()
            z=(int(game[0,i]),int(game[0,1-i]),1,1,(23,23),())
            for t in range(TIMES[-1]+1):
                f=game[t]
                assert z[i]==f[0] and z[i+2]==f[2] and z[4][0]==f[4]
                w.observe(k,z,i,t);v.update(k,z,i,t,w)
                if t in TIMES:
                    x.append(v.vector(k,z,i,t,w))
                    row.append((j,s,b,t,int(z[i]//4%k.w<k.w//2),min(w.bad),int(w.strong(7)),w.dry,typ))
                w.last=int(f[6]);z,_=step(k,z,int(f[6+i]),int(f[7-i]))
    target.parent.mkdir(exist_ok=True)
    x=np.asarray(x,'f');row=np.array(row,'i')
    np.savez_compressed(target,x=x,ids=row,signature=osig)
    return x,row
def bundle(js):
    d=[points(j)for j in js]
    assert all(u is not None for u in d)
    return tuple(np.concatenate(x)for x in zip(*d))
def fit(x,row,seed=4730313):
    rng=np.random.default_rng(seed)
    z=x.mean(0)
    g=1/np.maximum(x.std(0),.025)
    u=np.clip((x-z)*g,-4,4)
    q=row[:,8]
    b1=56;b2=28
    p=[]
    for a,b in [(len(z),b1),(b1,b2),(b2,3)]:
        p.extend([(rng.standard_normal((a,b))/np.sqrt(a)).astype('f'),np.zeros(b,'f')])
    mm=[np.zeros_like(t)for t in p];ss=[np.zeros_like(t)for t in p]
    step=0;history=[]
    for k in range(45):
        frac=k/45;alpha=.003*(1.-.86*frac)
        a=rng.permutation(len(x));acc=0
        for j in range(0,len(x),256):
            ix=a[j:j+256];y=u[ix].copy()
            y[rng.random(y.shape)<.065]=0
            y+=rng.normal(0,.033,size=y.shape).astype('f')
            r=np.tanh(y@p[0]+p[1]);s=np.tanh(r@p[2]+p[3])
            t=s@p[4]+p[5]
            a0=np.exp(t-t.max(1,keepdims=True));v=a0/a0.sum(1,keepdims=True)
            target=q[ix];acc+=np.sum(v.argmax(1)==target)
            v[np.arange(len(ix)),target]-=.979
            v-=.007;v*=np.choose(target,[1.55,1.3,1.])[:,None]/len(ix)
            ds=(v@p[4].T)*(1-s*s);dr=(ds@p[2].T)*(1-r*r)
            grad=[y.T@dr,dr.sum(0),r.T@ds,ds.sum(0),s.T@v,v.sum(0)]
            step+=1
            for w,m,d,a1 in zip(p,mm,ss,grad):
                m*=.9;m+=.1*a1;d*=.999;d+=.001*a1*a1
                w-=alpha*np.sqrt(1-.999**step)/(1-.9**step)*m/(np.sqrt(d)+.00001)
        history.append(float(acc/len(x)))
    return (z,g,*p),history
def run():
    x,ids=bundle(range(24));p,curve=fit(x,ids)
    out=D/'tell/tell26.npz'
    np.savez_compressed(out,**dict(zip(('center','gain','A','a','B','b','C','c'),p)))
    save(D/'tell/tell26.json',dict(train='wat_train',size=len(x),history=curve,source=sha(__file__),model=sha(out)))
    y,ii=bundle(range(24,32));pr=predict(y,p);conf=pr[:,2]
    for t in TIMES:
        f=ii[:,3]==t
        print(t,'accuracy',round((pr[f].argmax(1)==ii[f,8]).mean(),3),end=' ')
        for label in range(3):
            h=conf[f&(ii[:,8]==label)]
            print(label,len(h),round(h.mean(),2),sum(h>.80),sum(h>.95),end=' ')
        print(flush=True)
    np.savez_compressed(D/'tell/diagnostic.npz',p=pr,ids=ii)
if __name__=='__main__':
    guard(3700)
    if len(sys.argv)==1:run()
    else:
        for j in range(*map(int,sys.argv[1:])):points(j)
