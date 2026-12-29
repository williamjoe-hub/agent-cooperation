from lab23 import *
from collections import Counter
def fit(groups,seed):
    samples=[]
    for p in sorted((D/'learn').glob('*.npz')):
        if int(p.name.split('-')[0])in groups:
            with np.load(p)as a:samples.append((a['X'],a['y']))
    x,y=[np.concatenate(k)for k in zip(*samples)]
    u=x.mean(0);s=np.maximum(x.std(0),.06);x=(x-u)/s
    n=x.shape[1];w=64
    rng=np.random.default_rng(seed)
    params=[(rng.normal(size=(n,w))*(1.5/n)**.5).astype('f'),np.zeros(w,'f'),rng.normal(0,.10,(w,4)).astype('f'),np.zeros(4,'f')]
    first=[np.zeros_like(v) for v in params];second=[v.copy()for v in first];t=0
    Y=np.eye(4,dtype='f')[y]*.998+.0005
    for epoch in range(27):
        order=rng.permutation(len(y))
        lr=.003 if epoch<20 else .0008
        ok=0
        for j in range(0,len(order),320):
            ids=order[j:j+320];a,b,c,d=params
            z=x[ids];h=np.maximum(z@a+b,0);v=h@c+d
            ok+=np.sum(v.argmax(1)==y[ids])
            v=np.exp(v-v.max(1,keepdims=True));p=v/v.sum(1,keepdims=True)
            ds=(p-Y[ids])/len(ids);dz=(ds@c.T)*(h>0)
            t+=1
            for i,g in enumerate((z.T@dz,dz.sum(0),h.T@ds,ds.sum(0))):
                first[i]=.9*first[i]+.1*g
                second[i]=.999*second[i]+.001*g*g
                params[i]-=lr*(1-.999**t)**.5/(1-.9**t)*first[i]/(np.sqrt(second[i])+1e-7)
    a,b,c,d=params
    B=b-(u/s)@a;A=a/s[:,None]
    print(len(samples),len(y),ok/len(y),flush=True)
    return A,B,c,d
if __name__=='__main__':
    maps=[int(k)for k in sys.argv[2:]]
    np.savez(D/(sys.argv[1]+'.npz'),*fit(maps,172334))

