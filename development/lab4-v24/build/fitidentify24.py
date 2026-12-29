from lab24 import *
from fitstyle24 import train,evaluate
from identify24 import features
def group(name):
    arr=np.concatenate([np.load(p)for p in sorted((D/'features'/f'tr_{name}').glob('*.npy'))])
    raw=[]
    for row in arr.tolist():
        m,g,i,j,t,n=row[:6]
        y=0 if g==7 else g-2
        raw.append([m,i,j,y,t,*features(t,n,row[8:14],row[14:17],row[17:24],row[24:])])
    return np.array(raw,'f')
if __name__=='__main__':
    a=group('style');b=group('base')
    full=np.concatenate((a,b))
    tests={}
    for subset in ((0,1,5),(4,6,7,9)):
        train_d=full[~np.isin(full[:,0],subset)]
        test=b[np.isin(b[:,0],subset)]
        net=train(train_d)
        print('test',subset,len(test),flush=True)
        tests[str(subset)]=evaluate(net,test)
    net=train(full)
    np.savez(D/'identify24.npz',**dict(zip('AaBbCc',net)))
    score=evaluate(net,b)
    save(D/'identify24.json',dict(n=len(full),test=tests,apparent=score,model=sha(D/'identify24.npz'),script=sha(__file__)))

