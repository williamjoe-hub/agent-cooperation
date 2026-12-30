"""Fit conditional improvement and validate against held training *partners*."""
from setup30 import *
import vendor30 as obs
import argparse

def collapse(folder,cap):
    first=read(folder/'config.json')
    X=[];Y=[];R=[];K=[];S=[];steps=[];digests={}
    for pack in range(cap):
        f=folder/f'pack{pack}.npz'
        if not f.is_file() or not f.with_suffix('.json').exists():break
        digests[pack]=sha(f)
        assert digests[pack]==read(f.with_suffix('.json'))['digest']
        with np.load(f)as data:
            scene,raw=data['meta'],data['games']
            ys=data['score'];clock=data['pace']
        for t in np.unique(scene[:,2]):
            use=scene[:,2]==t
            X.append(obs.describe(raw[use],int(t),scene[use,0],9))
            R.append(ys[use])
            K.append(scene[use,1])
            steps.append(scene[use,2])
            S.append(scene[use,0])
            y=ys[use,1:]-ys[use,:1]
            bonus=clock[use,1:]-clock[use,:1]
            Y.append(np.clip(y+.24*bonus-.4*((ys[use,1:]==0)*1.-(ys[use,:1]==0)),-2.65,2.65))
    return tuple(np.concatenate(v)for v in (X,Y,R,K,S,steps))+(digests,)
def net(X,Y,rng,n):
    d=X.shape[1];h1=56;h2=24;out=Y.shape[1]
    def rnd(w,h,i):return (rng.standard_normal((w,h))*i/np.sqrt(w)).astype('f')
    def zero(h):return np.zeros((1,h),'f')
    w=[rnd(d,h1,.54),zero(h1),rnd(h1,h2,.63),zero(h2),rnd(h2,out,.156),zero(out)]
    v=[np.zeros_like(t)for t in w]
    s=[t.copy()for t in v]
    count=0;bs=384
    sub=rng.choice(len(X),int(.91*len(X)),replace=False)
    for ep in range(n):
        rate=.0029*(1.-.8*ep/n)
        order=rng.permutation(sub)
        for i in range(0,len(order)-32,bs):
            count+=1
            k=order[i:i+bs];x=X[k];y=Y[k]
            keep=rng.random(x.shape)>.042
            x=x*(keep/.958).astype('f')
            A,a,B,b,C,c=w
            p=np.tanh(x@A+a);q=np.tanh(p@B+b)
            delta=(q@C+c)-y
            j=np.clip(delta,-1.55,1.55)/len(y)
            z=(j@C.T)*(1.-q*q);u=(z@B.T)*(1.-p*p)
            g=(x.T@u,u.sum(0),p.T@z,z.sum(0),q.T@j,j.sum(0))
            r=rate*np.sqrt(1.-.987**count)/(1.-.86**count)
            for a0,b0,p0,y0 in zip(v,s,w,g):
                a0*=.86;a0+=.14*y0
                b0*=.987;b0+=.013*(y0*y0)
                p0*=1.-.04*rate;p0-=r*a0/(np.sqrt(b0)+.000001)
    return w
def fit(x,y,n,models,seed):
    rng=np.random.default_rng(seed)
    mu=x.mean(0)
    scale=1/np.maximum(x.std(0),.072)
    xx=np.clip((x-mu)*scale,-4.,4.)
    ws=[net(xx,y.astype('f'),rng,n) for _ in range(models)]
    return dict(mu=mu,scale=scale,**{key:np.stack(v)for key,v in zip('AaBbCc',zip(*ws))})
def report(r,vals):
    mean=vals.mean(0);std=vals.std(0)
    rates={}
    for cut in (-1.,.0,.045,.090,.145,.224):
        score=mean-.58*std
        idx=1+score.argmax(1)
        idx[score.max(1)<cut]=0
        delta=r[np.arange(len(idx)),idx]-r[:,0]
        rates[cut]=[round(float(delta.mean()),4),int((idx>0).sum()),int(delta.sum())]
    return rates
def run(a):
    budget(a.guard)
    root=HOME/'teaching/vendor'/a.name
    x,y,r,peer,role,phase,digests=collapse(root,a.cap)
    print(a.tag,len(x),'cols',x.shape[1],'avg',np.round(r.mean(0),4),'oracle',np.round(r.max(1).mean(),3),flush=True)
    stamp=read(root/'config.json')
    keep=len(r);val=np.zeros((a.members,len(r),y.shape[1]),'f')
    seen=sorted(set(peer))
    rng=np.random.default_rng(a.seed)
    sets=np.array_split(rng.permutation(seen),a.folds)
    for j,held in enumerate(sets):
        budget(a.reserve)
        tr=~np.isin(peer,held)
        w=fit(x[tr],y[tr],a.epochs,a.members,a.seed+3541*j)
        val[:,~tr]=obs.predict(x[~tr],w)
    rates=report(r,val)
    print('out of partner',rates,flush=True)
    for t in sorted(set(phase)):
        u=phase==t
        print(t,len(r[u]),'pred',np.round(val[:,u].mean((0,1)),3),'best',report(r[u],val[:,u])[.045],flush=True)
    weights=fit(x,y,a.epochs,a.members*2,a.seed)
    dest=HOME/'nets'/a.tag;dest.mkdir(exist_ok=True)
    file=dest/f'net{a.cap}.npz';assert not file.exists()
    np.savez_compressed(file,**weights)
    save(dest/'current.json',dict(config=vars(a),source=stamp,proof=digests,program=memo([P/'vendorfit30.py',P/'vendor30.py']),
         agreements=rates,checkpoints={a.cap:sha(file)}))
    np.savez_compressed(dest/f'out{a.cap}.npz',val=val,r=r,peer=peer,role=role,phase=phase)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name');a.add_argument('tag')
    for k,v in dict(epochs=9,folds=5,members=5,cap=144,seed=12637,guard=2410,reserve=1630).items():a.add_argument('--'+k,default=v,type=type(v))
    run(a.parse_args())

