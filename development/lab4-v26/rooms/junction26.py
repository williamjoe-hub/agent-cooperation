from sweep26 import *
def ladder(active,d,pred,n,delay,cut,extra,stop):
    X=d['A'];steps=np.array(TICKS)
    err=np.rint(X[:,:,2]*steps[None,:])
    access=(d['active']==0)&(steps>=delay)&(steps<=stop)
    permit=(err>=4)&(err>.12*steps+.25)
    passing=(pred[:,:,1]>cut)
    if extra==1:passing&=(pred[:,:,3]<.18)&(pred[:,:,2]<.18)
    if extra==2:passing&=(pred[:,:,3]<.15)&(pred[:,:,2]<.10)&(pred[:,:,0]<.18)
    if extra==3:passing&=(pred[:,:,3]<.20)&(X[:,:,16]<.14)
    tr=access&permit&passing
    return np.where(active,1,np.where(tr,2,0))
def assess(sel,v0,v1,b,y):
    steps=np.array(TICKS);first=(sel>0).argmax(1)
    vote=sel[np.arange(len(sel)),first]
    when=np.where(vote>0,steps[first],400)
    g=vote[:len(b)];a=when[:len(b)]
    score=b.copy()
    for j,src in enumerate([v0,v1]):
        for u,c in src.items():score[(a==u)&(g==j+1)]=c[(a==u)&(g==j+1)]
    m=y[:len(b)]
    R=[(score[m==i]-b[m==i]).mean()for i in range(3)]
    K=[(vote[y==i]==1).sum()for i in range(5)]
    U=[(vote[y==i]==2).sum()for i in range(5)]
    return np.array(R+[int((score==0).sum())]+K+U)
def merit(r):
    return .49*r[0]+.49*r[1]+.02*r[2]-.008*max(0,r[3]-15)-.003*r[7]-.007*r[12]-.025*(r[8]+r[13])
def candidates(p0,p1):
    d,j,v0,b=query(p0);_,_,v1,_=query(p1)
    entries=[]
    modes=itertools.product((.24,.34,.44),(3.,4.,5.),(20,24,30),(.37,.47,.56,.65,.74,.82),(0,1,2,3),(48,76))
    for cut,ratio,delay,y,extra,stop in modes:
        rows=[]
        for mode in ('cv','all'):
            t=fronts(d['A'],j[mode],d['active'],20,.12,.25,ratio,cut,2,4)
            f=ladder(t,d,j[mode],0,delay,y,extra,stop)
            rows.append(assess(f,v0,v1,b,d['y']))
        z=.6*merit(rows[0])+.4*merit(rows[1])
        entries.append((z,(cut,ratio,delay,y,extra,stop),np.stack(rows)))
    entries.sort(key=lambda a:-a[0])
    for c in (6,12,18,24,36,120):
        found=[r for r in entries if max(r[2][:,7]+r[2][:,12])<=c]
        if found:
            z,param,o=found[0];print(p0,p1,'limit',c,round(z,4),param,np.round(o,3))
    z,param,o=entries[0]
    print(p0,p1,'opt',round(z,4),param,np.round(o,3))
if __name__=='__main__':
    guard(4200);candidates(*sys.argv[1:])

