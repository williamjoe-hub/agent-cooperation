from chefmenu26 import *
def run():
    g=Menu()
    X=g.d['A'];y=g.y;t=g.t;wc=np.where(y==3)[0];assert len(wc)==144
    x=X[wc];p=g.p['cv'][wc];q=g.p['all'][wc]
    for k,n in enumerate(bcset):
        sel=g.d['p'][wc]==n
        ix=4
        z=x[sel,ix]
        v=z[:,110:113]
        dst=read(W/'studies'/'bc'/'basil_1100_30'/(n+'.json'))
        delta=np.asarray(dst['y'])-np.asarray(dst['b'])
        print(n,'score',round(delta.mean(),3),'prior',np.round(v.mean(0),2),'match',np.bincount(v.argmax(1),minlength=3).tolist(),'classification',np.round(p[sel,ix,:].mean(0),2),'distr',np.round(q[sel,ix,:].mean(0),2))
    print('cohort confidence at trial t30, classes and actual outcomes under basil t30')
    idx=4
    v=x[:,idx,110:113]
    raw=np.vstack([np.asarray(read(W/'studies'/'bc'/'basil_1100_30'/(n+'.json'))[k]) for n in bcset for k in ('y','b')]).reshape(len(bcset),2,-1)
    d=(raw[:,0]-raw[:,1]).ravel()
    for c in (0,1,2):
        take=v.argmax(1)==c
        print(c,int(take.sum()),float(d[take].mean()),np.round(np.array([d[take&((v[:,c]-np.max(np.delete(v,c,1),1))>=th)].mean()for th in (0.,.01,.05,.10)]),3))
    for n in ('joint','slow','raw','imitation','rule'):
        c=['joint','slow','raw','imitation','rule'].index(n)
        v=X[y==c,4,110:113]
        print(c,np.bincount(v.argmax(1),minlength=3),np.round(v.mean(0),2))
if __name__=='__main__':guard(4200);run()
