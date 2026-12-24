from agents19 import *
from sign19 import Record
def decodekey(v,i):
    x=(v>>34)&0xffffff
    items=[]
    while x:
        items.append((x&127,5 if x&128 else 3));x>>=8
    a,b,c,d=v>>25&511,v>>16&511,1+(v>>13&7)*2,1+(v>>10&7)*2
    return ((b,a,d,c) if i else (a,b,c,d))+(((v>>5&31),v&31),tuple(items))
def collect(m):
    k=kitchen(initial(public()[m],1))
    out=[]
    for file in sorted((D/'corpus').glob(f'{m}-*-*.bin')):
        _,g,name,i=file.stem.split('-')
        g,i=int(g),int(i)
        tprev=999
        rows=np.fromfile(file,dtype=[('code','<u8'),('own','u1'),('other','u1'),('t','<u2'),('r','<u4')])
        for v,a,b,t,r in rows:
            t=int(t)
            if t<=tprev:cl=Record()
            tprev=t
            if t>200:continue
            z=decodekey(int(v),i)
            cl.update(k,z,i);cl.sent(int(a))
            if t in (10,17,25,40,67,93,150,200):out.append([g,t,*cl.summary()])
    return m,np.array(out)
def train(m,rows):
    g,t=rows[:,:2].T
    x=rows[:,2:]
    X=np.column_stack([np.ones(len(x)),x])
    weights=np.where(g==0,.15,1.)*np.minimum(t,90)/90
    W=X.T*weights
    coeff=np.linalg.solve(W@X+np.diag([0]+[.16]*x.shape[1]),W@(g==2))
    p=X@coeff
    print(m,'coeff',coeff.round(1))
    for v in (17,40,93,200):
        print(v,*[np.round(np.percentile(p[(t==v)&(g==l)],[5,50,95]),2).tolist()for l in range(3)])
    return coeff
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:
        result={str(m):train(m,x).tolist()for m,x in pool.map(collect,[9,1,5,7,4])}
    save(D/'discrim.json',result)

