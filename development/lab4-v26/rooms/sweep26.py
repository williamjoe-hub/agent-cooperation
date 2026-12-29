from fastgate26 import *
import itertools
def fronts(X,P,active,delay,rate,offset,ratio,cut,early,minerr):
    steps=np.array(TICKS)
    err=np.rint(X[:,:,2]*steps[None,:])
    cond=(err>=minerr)&(err>steps*rate+offset)&(active==0)
    has=(X[:,:,9]>.5)|(X[:,:,10]>.5)
    hot=(P[:,:,0]>cut)&(P[:,:,0]>ratio*(P[:,:,3]+P[:,:,4]))
    if early==1:hot&=has
    if early==2:hot&=(has|(P[:,:,0]>.70))
    if early==3:hot&=(has|(steps>=38))
    if early==4:hot&=(X[:,:,16]>.03)
    return cond&hot&(steps>=delay)&(steps<=76)
def measure(hit,v,b,y):
    steps=np.array(TICKS);a=np.where(hit,steps,400).min(1)
    t=a[:len(b)];q=b.copy()
    for u,c in v.items():q[t==u]=c[t==u]
    y0=y[:len(t)]
    delta=q-b
    metrics=[delta[y0==i].mean()for i in range(3)]
    counts=[int((a[y==i]<400).sum())for i in range(5)]
    return metrics+counts+[int((q==0).sum()),float(a[a<400].mean())]
def score(M):
    active,passive,raw,na,npas,nr,nb,nrule,ns,when=M
    return .57*active+.4*passive+.1*raw-.003*nb-.044*nrule-.004*max(0,ns-15)
def search(name):
    d,j,v,b=query(name);X=d['A'];y=d['y']
    candidates=[]
    for opt in itertools.product((12,16,20),(.08,.12,.16),(.25,.8),(0.,1.,2.,3.,4.),(.24,.34,.44,.54,.64),(0,1,2),(2,3,4)):
        m=[]
        for tag in ('cv','all'):
            h=fronts(X,j[tag],d['active'],*opt)
            m.append(measure(h,v,b,y))
        s=min(score(z)for z in m)*.6+np.mean([score(z)for z in m])*.4
        candidates.append((s,opt,m))
    candidates.sort(reverse=True)
    for limit in (0,12,24,60,100):
        try:
            s,opt,m=next(t for t in candidates if max(x[6]for x in t[2])<=limit and max(x[7]for x in t[2])==0)
            print(limit,round(s,3),opt,np.round(m,3),flush=True)
        except StopIteration:pass
    print('top',candidates[0])
if __name__=='__main__':
    guard(4200)
    search(sys.argv[1])

