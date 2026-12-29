from bench25 import *
BC=['plum','tulip','orchid','jade','lake','ocean']
def path(tag,m,n,s='probe'):
    return R/'studies'/s/tag/f'{m}-{n}.json'
def result(tag,m,n,s='probe'):
    return np.array(read(path(tag,m,n,s))['orders']).ravel()
def get(tag,m,n,s='probe'):
    with np.load(path(tag,m,n,s).with_suffix('.npz'),allow_pickle=False)as z:
        return z['tr'].reshape(-1,400,24)
def split(x,m):
    w=len(public()[m]['grid'][0])
    return x[:,0,0]//4%w<w//2
def report(m,a,b,names,s='probe',detail=True):
    table=[]
    for name in names:
        if not path(a,m,name,s).exists()or not path(b,m,name,s).exists():continue
        left=split(get(a,m,name,s),m)
        p=result(a,m,name,s);q=result(b,m,name,s)
        y=np.stack([p,q,left, q>p,q<p,q==p,p==0,q==0],axis=1)
        table.append(y)
        if detail:print(name,*np.round((p.mean(),q.mean(),(q-p).mean(),p[left].mean(),q[left].mean(),p[~left].mean(),q[~left].mean()),2),*y[:,3:].sum(0))
    if len(table):
        v=np.concatenate(table)
        p,q,l=v[:,:3].T;l=l.astype(bool)
        print(m,'n',len(v),'avg',*np.round((p.mean(),q.mean(),(q-p).mean(),p[l].mean(),q[l].mean(),p[~l].mean(),q[~l].mean()),3),'WLT/zero',*v[:,3:].sum(0))
if __name__=='__main__':
    import sys
    _,n,a,b,*x=sys.argv
    names=sum([BC if t=='bc'else deck(t,int(n))for t in x],[])
    report(int(n),a,b,names)
