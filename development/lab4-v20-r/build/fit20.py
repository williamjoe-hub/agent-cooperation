from agents20 import *
from belief20 import Belief
def decode_state(k):
    items=k>>34;l=[]
    while items:
        l.append((items&127,5 if items&128 else 3));items>>=8
    return ((k>>25)&511,(k>>16)&511,((k>>13)&7)*2+1,((k>>10)&7)*2+1,((k>>5)&31,k&31),tuple(l))
def extract(m):
    k=kitchen(initial(public()[m],1));rows=[]
    for path in sorted((D/'corpus').glob(str(m)+'-*-*.bin')):
        data=np.fromfile(path,dtype=[('k','<u8'),('a','u1'),('b','u1'),('t','<u2'),('d','<u4')])
        group=int(path.stem.split('-')[1])
        prev=-20
        for key,a,b,t,d in data.tolist():
            if t!=prev+1:r=Belief()
            prev=t
            if t>220:continue
            z=decode_state(key)
            r.update(k,z,0)
            if r.n in (4,7,10,16,24,35,50,80,125,200):rows.append([group,r.n]+r.vector())
            r.sent(a)
    print(m,len(rows),flush=True)
    return np.array(rows)
def fit(x):
    a=x[:,2:];y=np.eye(3)[x[:,0].astype(int)]
    c=np.zeros((a.shape[1],3))
    for i in range(1800):
        s=a@c
        p=np.exp(s-s.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        g=a.T@(p-y)/len(y)+.00021*c
        if i==0:m,v=0,0
        m=.9*m+.1*g;v=.99*v+.01*g*g;c-=.042*m/(v**.5+1e-7)
    for mask in (x[:,1]<=10,x[:,1]>=35):
        print((y[mask].T@np.eye(3)[s[mask].argmax(1)]).astype(int).tolist())
    return c
if __name__=='__main__':
    keys=[1,4,5,6,7,9]
    with ProcessPoolExecutor(3) as pool:samples=list(pool.map(extract,keys))
    c=fit(np.vstack(samples))
    out={str(k):(.65*fit(x)+.35*c).tolist()for k,x in zip(keys,samples)}
    out['shared']=c.tolist()
    save(D/'belief.json',out)

