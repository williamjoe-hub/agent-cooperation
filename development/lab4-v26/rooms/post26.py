from probeall26 import *
def moments(tr):
    same=np.zeros(tr.shape[:2],int)
    hold=same.copy();empty=same.copy()
    sold=np.cumsum(tr[:,:,10],axis=1)-tr[:,:,10]
    for t in range(1,400):
        z=tr[:,t-1]
        fed=((z[:,2]!=z[:,8])&np.isin(z[:,16],(6,32,17)))|((z[:,3]!=z[:,9])&np.isin(z[:,17],(6,32,17)))
        same[:,t]=np.where(z[:,15]>0,same[:,t-1]+1,0)
        hold[:,t]=np.where(z[:,3]==z[:,9],hold[:,t-1]+1,0)
        empty[:,t]=np.where(fed,0,empty[:,t-1]+1)
    return same,hold,empty,sold
def trial(p):
    o=Roller(9,'tray26',tag='tray2')
    logs=[d for name in o.names for d in read(path('tray2',9,name,'dev'))['debug']]
    kinds=np.array([q.get('kind','')for q in logs])
    cuts=np.array([q.get('t',400)for q in logs])
    groups=np.where(np.isin(o.group,['warm','example','mate0','mate1']),0,np.where(o.group=='raw',2,1))
    a,b,c,d=moments(o.tr);t=np.arange(400)
    defs={}
    for j in range(11):
        q=((t>=70)&(t<305))
        if j==0:sel=(c>=42)
        if j==1:sel=(c>=58)
        if j==2:sel=((t>=105)&(d==0)&(c>=25))
        if j==3:sel=((t>=125)&(d==0))
        if j==4:sel=(c>=35)&((a>=7)|(b>=45))
        if j==5:sel=(c>=30)&(b>=40)
        if j==6:sel=(c>=29)&(a>=8)
        if j==7:sel=(a>=25)
        if j==8:sel=(c>=31)&(a>=6)&(d==0)
        if j==9:sel=(c>=42)&(d==0)
        if j==10:sel=(c>=56)&(d==0)
        ix=np.where(q&sel&(t>cuts[:,None]+10),t,400).min(1)
        defs[j]=ix
    for kind in ('abacus','basil','tonic'):
        idx=kinds==kind
        print(kind,'size',idx.sum(),'zero',(idx&(o.base==0)).sum(),flush=True)
    directory=W/'blend'
    for name,e in p:
        for key,ticks in defs.items():
            if available()<4200:guard(4200)
            v=o.test(name,e,ticks,1)[:,0]
            assert np.array_equal(v[ticks==400],o.base[ticks==400])
            diff=v-o.base
            def info(mask):
                q=(ticks<400)&mask
                return (int(q.sum()),int(diff[q].sum()),int(((o.base==0)&q).sum()-((v==0)&q).sum()))
            print(name,e,key,'by route',*[info(kinds==k)for k in ('abacus','basil','tonic')],'by school',*[info(groups==g)for g in (0,1)],flush=True)
            np.savez_compressed(directory/f'break_{name}_{e}_{key}.npz',v=v,base=o.base,ticks=ticks,groups=groups,kinds=kinds)
if __name__=='__main__':
    guard(4200)
    trial([('abacus',900),('tonic',1500),('pad',1)])
