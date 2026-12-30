"""Conservative local policy-improvement test. Equal streams for incumbent and alternative moves."""
from narrows29Fit import *
def unpack_key(k):
    k=int(k)
    return (k>>25&511,k>>16&511,((k>>13&7)<<1)+1,((k>>10&7)<<1)+1,k>>5&31,k&31,(k>>34)-1)
def readrun(stem):
    with np.load(DB/(stem+'.npz'))as f:
        return f['keys'],f['stats'],f['samples']
def weight(x,version):
    s,w,t,n,f,l,b,q,stop,span,j,i,clock,g=x.transpose(3,0,1,2)
    remain=(stop==400)
    if version==0:
        return .62*s+.23*w+.15*t-.0015*b
    if version==1:
        return .85*s+.15*w-.003*b
    if version==2:
        return np.where(remain,.86*n+.14*w,.44*w+.25*s+.25*t+.06*n)-.00066*b
    if version==3:
        return np.where(remain,.91*n+.09*s,.45*w+.3*t+.25*s)-.00135*b
    if version==4:
        return np.where(remain,.96*n+.04*w,.60*s+.40*w)-.00065*b
    if version==5:
        return .70*t+.30*s-.0022*b
    raise ValueError(version)
def select(raw,version,risk,threshold,controls=0,minimum=0,debug=0):
    keys,x,counts=raw
    n=len(keys);ix=np.arange(n);base=(keys>>34).astype('i')-1
    v=weight(x,version)
    delta=v-v[ix,:,base][:,:,None]
    use=(x[:,:,:,9]>0)
    ok=use.all(axis=1)
    d=np.zeros((n,6),float)
    w=np.zeros((n,6),int)
    r0=np.zeros((n,6),int)
    var=np.zeros((n,6),float)
    profiles=ix[:,None],np.arange(delta.shape[1])[None,:]
    peer=x[ix,:,base,10].astype('i')
    unique=np.array([len(set(z))for z in peer])
    mean=delta.mean(axis=1)
    signal=mean.copy()
    stderr=delta.std(axis=1)*((1./max(1,x.shape[1]-1))**.5)
    mdev=(delta>1.e-3).sum(axis=1)-(delta<-.001).sum(axis=1)
    for h in range(6):
        valid=(peer>=0)&(delta[:,:,h]!=0)
        w[:,h]=valid.sum(axis=1)
    if controls&2:
        # Require net positive support from at least two halves of the stream.
        parts=[delta[:,r::2,:].mean(1) for r in [0,1]]
        ok&=(np.minimum(*parts)>0)
    if controls&4:
        ok&=(mdev>0)
    if controls&8:
        mask=peer%2
        for z in (0,1):
            part=(delta*(mask[:,:,None]==z)).sum(axis=1)/np.maximum(1,(mask==z).sum(axis=1))[:,None]
            ok&=part>0
    if controls&16:
        ok&=mean>0
        signal+=np.clip(mdev,-8,8)*.0015
    if controls&32:
        # Skip changing completed interactions or inserting explicit waits.
        ok[base==5,:]=False;ok[:,4:6]=False
    if controls&64:
        ok[:,:]&=base[:,None]!=4
    if controls&128:
        ok[:,:]&=base[:,None]==4
    if controls&256:
        ok[:,:]&=(keys[:,None]>>13&7)==0
    if controls&512:ok[:,:]&=(keys[:,None]>>13&7)==1
    if controls&1024:ok[:,:]&=unique[:,None]>=3
    if controls&2048:
        ok[:,:]&=(mean+delta.min(axis=1)*.08)>0.
    signal-=risk*stderr
    signal[~ok]=-100
    choices=signal.argmax(axis=1)
    top=signal[ix,choices]
    accepted=(top>threshold)&(counts[:,0]>=minimum)
    ids=ix[accepted]
    value=mean[ids,choices[ids]]
    if debug:
        print('accepted',len(ids),len(keys),'expected',float((value*counts[ids,0]).sum()),'uses',counts[ids,0].sum(),'wins',mdev[ids,choices[ids]].sum())
        for a in sorted(ids,key=lambda j:top[j]*counts[j,0],reverse=True)[:debug]:
            b=choices[a]
            print('key',unpack_key(keys[a]),'move',b,'n',counts[a,0],'vote',mdev[a,b],'peers',unique[a],'mean',round(mean[a,b],4),'se',round(stderr[a,b],4))
    return keys[ids].copy(),choices[ids].astype('u1')
def parse(row):
    values=row.split(',')
    a=int(values[0]);b=float(values[1]);q=float(values[2]);z=int(values[3]) if len(values)>3 else 0
    c=list(map(int,values[4:]))
    return (a,b,q,z),tuple(c+([30,296,6,0][len(c):]))
def evaluate(data,settings,verbose=False):
    dll=load(*data[:2])
    info,logs,u,base,g=data[2:]
    change(dll,(0,400,1,0))
    raw,K,t=simulate(dll,data,True,False,False)
    y=raw[:,0]
    names=list(sorted(set(g)))
    print('native-vs-recorded',int((y-base).sum()) if base is not None else '-',len(y),' '.join(names)if len(names)<12 else '',flush=True)
    partners=np.take(data[0],info[:,1])
    diff=[]
    for tag,params,book in settings:
        if not len(book[0]):continue
        budget(3220)
        change(dll,params,book)
        a,b,gap,mode=params
        touched=np.isin(K[:,a:b],book[0],kind='sort').any(axis=1) if mode==0 else np.ones(len(y),bool)
        rows=int(touched.sum())
        if not rows:continue
        dset=(*data[:2],info[touched].copy(),logs[touched].copy(),u[touched].copy(),None,None)
        result,_,_=simulate(dll,dset)
        z=raw.copy();z[touched]=result
        d=z[:,0]-y
        groups=[int(d[g==r].sum()) for r in names]
        who={n:int(d[partners==n].sum())for n in set(partners)}
        print(tag,len(book[0]),rows,'net',d.sum(),'wins',int((d>0).sum()),'loss',int((d<0).sum()),'peers',sum(v>0 for v in who.values()),sum(v<0 for v in who.values()),'groups',groups if len(groups)<12 else '-','cost',int((z[:,2]-raw[:,2]).sum()),flush=True)
        if verbose:print({k:v for k,v in sorted(who.items())if v},flush=True)
        diff.append((tag,params,d))
    return diff
def main(a):
    budget(3220)
    reports=readrun(a.tag)
    fixed=[]
    for k in a.options:
        rule,params=parse(k)
        keys,acts=select(reports,*rule,debug=a.debug)
        fixed.append((k,params,(keys,acts)))
    if a.st=='none':return
    if a.st=='train':data=training(5267413,'mixed',a.each)
    else:data=validation(a.st)
    scores=evaluate(data,fixed,a.verbose)
    if a.out:
        dest=DB/(a.out+'.npz')
        assert not dest.exists()
        np.savez_compressed(dest,settings=np.array([z[0]for z in scores]),delta=np.array([z[2]for z in scores]),group=data[-1],peer=np.take(data[0],data[2][:,1]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('st');p.add_argument('options',nargs='+')
    p.add_argument('--debug',type=int,default=0);p.add_argument('--each',type=int,default=6)
    p.add_argument('--verbose',action='store_true');p.add_argument('--out')
    main(p.parse_args())
