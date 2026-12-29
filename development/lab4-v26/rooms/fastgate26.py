from fitgate26 import *
import probe26
import probeall26
def scores(tag,epochs,times):
    o=Roller(9,tag)
    for at in epochs:
        net,stamp=at.split('_');epoch=int(stamp)
        control=o.test(net,epoch,400)
        assert np.array_equal(control[:,0],o.base)
        print('check',at,len(o.base),control[:,2].sum(),flush=True)
        out=W/'fork';out.mkdir(exist_ok=True)
        for t in times:
            target=out/f'{net}_{epoch}_{t}_1.npz'
            if not target.exists() or not np.array_equal(np.load(target)["labels"],o.group):
                if available()<4200:guard(4200)
                z=o.test(net,epoch,t,config=1)
                np.savez_compressed(target,summary=z,names=o.names,base=o.base,labels=o.group)
            else:z=np.load(target)['summary']
            o.show(z,(net,epoch,t))
def query(name):
    d=data();j=np.load(W/'fit'/'decision.npz')
    out=W/'fork'
    v={}
    for t in TICKS:
        p=out/f'{name}_{t}_1.npz'
        if not p.exists():continue
        b=np.load(p)
        assert np.array_equal(b['labels'],d['h'][:len(b['labels'])])
        assert list(b['names'])==list(d['p'][:len(b['labels']):16])
        v[t]=b['summary'][:,0]
    base=b['base']
    return d,j,v,base
def action(d,pred,tset,threshold,mode):
    X=d['A'];a=d['active'];take=np.zeros(X.shape[:2],bool)
    for j,t in enumerate(TICKS):
        if t not in tset:continue
        x=X[:,j]
        bad=np.rint(x[:,2]*t);ll=x[:,3]*t;got=x[:,9]>0
        idle=~(x[:,9:14]>0).any(1)
        cond=(bad>.09*t+.4)|(ll<-.55*t-2)
        if mode in (1,3):cond=(bad>.13*t+.4)|(ll<-.72*t-2)
        elif mode==4:cond=bad>.1*t+.15
        elif mode==5:cond=(t>=14)&(bad>.08*t+.3)
        elif mode==7:cond=bad>.08*t
        elif mode==9:cond=t>=14
        if mode in (2,3):cond &= got|(x[:,10]>0)
        if mode==6:cond &= (got|(x[:,10]>0)) & (t>=16)
        take[:,j]=cond & (pred[:,j,0]>=threshold) & (a[:,j]==0)
    return np.where(take,np.array(TICKS)[None,:],400).min(1)
def report(name):
    d,j,v,b=query(name)
    L=len(b)
    for x in ('cv','all'):
        print(x,name,'ticks',list(v),flush=True)
        for cut in (.18,.30,.42,.55,.68):
            for mode in (0,2,3,5):
                t=action(d,j[x],v,cut,mode)
                q=b.copy()
                for u,c in v.items():q[t[:L]==u]=c[t[:L]==u]
                delta=q-b
                pos=(d['y'][:L]==0)
                print(cut,mode,'gain',round(delta.mean(),3),'active',round(delta[pos].mean(),3),'other',round(delta[~pos].mean(),3),'zero',(q==0).sum(),'hits',[int((t[d['y']==i]<400).sum())for i in range(5)],'start',round(t[t<400].mean(),1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('flags',nargs='+')
    p.add_argument('--t',nargs='+',type=int,default=TICKS)
    p.add_argument('--skip',action='store_true')
    args=p.parse_args();guard(4200)
    if not args.skip:scores(args.model,args.flags,args.t)
    for label in args.flags:report(label)


