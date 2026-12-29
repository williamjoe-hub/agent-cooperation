from harvest26 import *
def report(tag,js=range(24,32),study='wat',groups=None):
    groups=groups if groups is not None else list(range(7))
    allrows=[]
    for j in js:
        m=water.make(j)
        for g in groups:
            n=names(j)[g]
            p=path(tag,m,n,study)
            if not p.exists():continue
            t=get('base',m,n,study);side=t[:,0,0]//4%len(terrain(m)['grid'][0])<len(terrain(m)['grid'][0])//2
            old=result('base',m,n,study);new=result(tag,m,n,study);delta=new-old
            r=read(p);hits=np.array(r['hits']).reshape(-1,2)[:,0]
            allrows.extend(np.column_stack([np.full(len(t),j),np.full(len(t),g),side,old,new,delta,hits]))
    a=np.array(allrows)
    print(tag,'g,s,n,V25,V26,gain,lost,better,Z0,Z1,active')
    for g,s in [('ppo',1),('ppo',0),('rule',1),('rule',0),('bc',1),('bc',0),('all',-1)]:
        ii=a[:,1];ix=(ii<3 if g=='ppo'else (ii>=3)&(ii<6)if g=='rule'else ii==6 if g=='bc'else ii>=0)
        b=a[ix&((s==-1)|(a[:,2]==s))]
        if not len(b):continue
        print(g,s,len(b),*b[:,3:6].mean(0).round(3),sum(b[:,5]<0),sum(b[:,5]>0),sum(b[:,3]==0),sum(b[:,4]==0),sum(b[:,6]>0))
    print('mean gain among maps',[(j,round(a[a[:,0]==j,5].mean(),2)) for j in js],flush=True)
    return a
if __name__=='__main__':
    for tag in sys.argv[1:]:report(tag)
