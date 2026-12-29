from lab24 import *
from sense24 import Style
from dynamics import initial
from core import kitchen
import argparse
def stream(z,role,npots):
    for a,b,h,g,u,v,items,n,act,*_ in z.tolist():
        if n>4:break
        if role:a,b,h,g=b,a,g,h
        it=tuple(((items>>(j*8))&127,5 if items&(128<<(j*8))else 3)for j in range(n))
        yield (a,b,h,g,(u,v) if npots==2 else (u,),it),act
def style(n):
    if n in ('balanced','delivery','patient'):return 0
    if n.startswith('pg'):return 4
    if n in ('mango','pilot','early','steel','cargo','amber','jade','olive','fjord'):return 1
    if n in ('lilac','clerk','moss','team','coop','rose','opal','lake'):return 2
    return 3
def extract(p):
    m,n=p.stem.split('_',1);m=int(m)
    k=kitchen(initial(public()[m],0))
    B=[]
    with np.load(p,allow_pickle=False) as f:games=f['z']
    for i,tapes in enumerate(games):
        for j,tape in enumerate(tapes):
            a=Style()
            for z,u in stream(tape,i,len(k.pots)):
                a.update(k,z,i)
                a.sent(u)
                if a.n in (5,8,12,16,20,26,32,42,55,70,86,104,128,142,164,182,220,270,320,375):
                    B.append([m,i,j,style(n),a.n,*a.features(k)])
    return np.array(B,'f')
def features(prefix,pick=None,saveit=True):
    out=D/'features'/prefix;out.mkdir(exist_ok=True,parents=True)
    xx=[]
    begin=time.perf_counter()
    for p in sorted((D/'records'/prefix).glob('*.npz')):
        if pick and int(p.name.split('_')[0])not in pick:continue
        q=out/(p.stem+'.npy')
        if q.exists():x=np.load(q)
        else:
            x=extract(p)
            if saveit:np.save(q,x)
        xx.append(x)
    arr=np.concatenate(xx)
    print(prefix,arr.shape,time.perf_counter()-begin,flush=True)
    return arr
def train(d):
    x=d[:,5:];t=d[:,3].astype('i')
    s=x.mean(axis=0);v=np.maximum(x.std(axis=0),.048);x=(x-s)/v
    n=80;k=40
    rng=np.random.default_rng(681247)
    params=[]
    for a,b in ((x.shape[1],n),(n,k),(k,5)):
        params.extend([(rng.normal(size=(a,b))*np.sqrt(1.4/a)).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(w)for w in params];w=[np.zeros_like(l)for l in params]
    y=np.eye(5,dtype='f')[t]*.998+.0004
    counts=np.bincount(t);lossw=(counts.mean()/counts)**.7;lossw[0]*=1.36
    step=0
    for epoch in range(28):
        rate=.003 if epoch<18 else .001 if epoch<24 else .00042
        ix=rng.permutation(len(t))
        for j in range(0,len(t),256):
            idx=ix[j:j+256]
            A,a,B,b,C,c=params
            u=x[idx];h=np.maximum(0,u@A+a);z=np.maximum(0,h@B+b);l=z@C+c
            l=np.exp(l-l.max(1,keepdims=True));p=l/l.sum(1,keepdims=True)
            dz=(p-y[idx])*lossw[t[idx],None].astype('f')/len(idx)
            dh=(dz@C.T)*(z>0)
            du=(dh@B.T)*(h>0)
            step+=1
            for i,g in enumerate((u.T@du,du.sum(0),h.T@dh,dh.sum(0),z.T@dz,dz.sum(0))):
                m[i]=.9*m[i]+.1*g;w[i]=.999*w[i]+.001*g*g
                params[i]-=rate*np.sqrt(1-.999**step)/(1-.9**step)*m[i]/(np.sqrt(w[i])+1.e-7)
    A,a,B,b,C,c=params
    return A/v[:,None],a-(s/v)@A,B,b,C,c
def evaluate(net,d):
    A,a,B,b,C,c=net
    x=d[:,5:];t=d[:,3].astype('i')
    y=(np.maximum(0,np.maximum(0,x@A+a)@B+b)@C+c).argmax(1)
    r={}
    for lo,hi in [(0,20),(20,60),(60,140),(140,500)]:
        z=(lo<=d[:,4])&(d[:,4]<hi)
        if not z.sum():continue
        q=np.bincount((5*t[z]+y[z]),minlength=25).reshape(5,5)
        print(lo,hi,int(z.sum()),round(float((y[z]==t[z]).mean()),4),q.tolist(),flush=True)
        r[lo]=q.tolist()
    return r
def fit():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='sense24');p.add_argument('--dev',nargs='+',default=['style'])
    p.add_argument('--test',nargs='+',default=['base'])
    args=p.parse_args()
    d=np.concatenate([features(k)for k in args.dev])
    net=train(d)
    np.savez(D/(args.tag+'.npz'),**dict(zip('AaBbCc',net)))
    a=evaluate(net,d)
    r={n:evaluate(net,features(n))for n in args.test}
    save(D/(args.tag+'.json'),dict(development=args.dev,validation=args.test,train_size=len(d),fit=a,others=r,sha256=sha(D/(args.tag+'.npz'))))
if __name__=='__main__':fit()

