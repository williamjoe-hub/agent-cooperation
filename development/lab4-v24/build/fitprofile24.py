from lab24 import *
def train(d):
    x=d[:,5:];t=d[:,3].astype('i')
    s=x.mean(axis=0);v=np.maximum(x.std(axis=0),.048);x=(x-s)/v
    n=80;k=40
    rng=np.random.default_rng(681247)
    params=[]
    for a,b in ((x.shape[1],n),(n,k),(k,6)):
        params.extend([(rng.normal(size=(a,b))*np.sqrt(1.4/a)).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(w)for w in params];w=[np.zeros_like(l)for l in params]
    y=np.eye(6,dtype='f')[t]*.997+.0005
    counts=np.bincount(t);lossw=(counts.mean()/counts)**.7;lossw[0]*=1.9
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
        q=np.bincount((6*t[z]+y[z]),minlength=36).reshape(6,6)
        print(lo,hi,int(z.sum()),round(float((y[z]==t[z]).mean()),4),q.tolist(),flush=True)
        r[lo]=q.tolist()
    return r

from identify24 import features
def group(name):
    arr=np.concatenate([np.load(p)for p in sorted((D/'features'/f'tr_{name}').glob('*.npy'))])
    raw=[]
    for row in arr.tolist():
        m,g,i,j,t,n=row[:6]
        y=0 if g==7 else 5 if g==8 else g-2
        raw.append([m,i,j,y,t,*features(t,n,row[8:14],row[14:17],row[17:24],row[24:])])
    return np.array(raw,'f')
if __name__=='__main__':
    a=group('style');b=group('base')
    s=group('actors');b=np.concatenate((b,s));full=np.concatenate((a,b))
    tests={}
    for subset in ((0,1,5),(4,6,7,9)):
        train_d=full[~np.isin(full[:,0],subset)]
        test=b[np.isin(b[:,0],subset)]
        net=train(train_d)
        print('test',subset,len(test),flush=True)
        tests[str(subset)]=evaluate(net,test)
    net=train(full)
    np.savez(D/'profile24.npz',**dict(zip('AaBbCc',net)))
    score=evaluate(net,b)
    save(D/'profile24.json',dict(n=len(full),test=tests,apparent=score,model=sha(D/'profile24.npz'),script=sha(__file__)))

