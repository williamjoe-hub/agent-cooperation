"""Development only: replay out-of-training imitation partners against frozen checkpoints."""
from setup30 import *
import mingle30,spot29 as spot,straitscore30,wakescore30
from pair30 import sources
import argparse,ctypes as c,collections,functools
@functools.lru_cache(2)
def host(width):
    d=c.CDLL(str(P/('orchard30.dll' if width==1088 else 'orchardwake30.dll')))
    u=c.c_void_p;i=c.c_int
    d.orchard30.argtypes=[u,i,u,u,u,u,u,u,i,i,u]
    d.orchard30.restype=i
    return d
@functools.lru_cache(6)
def peer(name):
    assert name in spot.BC
    actor=spot.hold24.peer(name)
    if hasattr(actor,'w'):
        c0=actor.cfg;temp,noise=c0['temperature'],c0['noise']
        kind={'distance':3,'pose':2}[c0['nav']];weights=actor.w
    else:kind=1;temp=actor.temperature;noise=actor.noise;weights=actor.weights
    out=[np.array([kind,temp],'f')]
    for value,shape in zip(weights,[(151,88),(88,),(88,64),(64,),(64,22),(22,)]):
        pad=np.zeros(shape,'f')
        pad[tuple(slice(s) for s in value.shape)]=value
        out.append(pad.ravel())
    return np.concatenate(out),noise
def inputs(pool,tag,maps,after,flat):
    dataset=[];labels=[];roll=[]
    for m in maps:
        root=sources(pool,tag,m)
        if not root:continue
        xx=sources(pool,'dory',m);data=[];raw=[];draws=[];ref=[];actual=[];partners=[]
        for file in sorted(root.glob(f'{m}-*.json')):
            name=file.stem.split('-',1)[1]
            if name not in spot.BC or not (xx/file.name).is_file():continue
            if not file.with_suffix('.npz').is_file():continue
            row=read(file);old=read(xx/file.name)
            assert row['cfg']['map']==old['cfg']['map']and row['seeds']==old['seeds']
            weights,noise=peer(name)
            with np.load(file.with_suffix('.npz'))as a:batch=a['tr']
            for i,series in enumerate(batch):
                for j,y in enumerate(series):
                    ev=row['debug'][i*len(series)+j]['aux']
                    tick=ev.get('start30',400)
                    if flat:
                        live=np.flatnonzero(y[:,18]==0)
                        tick=max(after,int(live[0]))if len(live)else 400
                    data.append((i,len(partners),tick))
                    raw.append(y)
                    ref.append(old['orders'][i][j]);actual.append(row['orders'][i][j])
                    rng=np.random.default_rng(row['seeds'][j]+2-i)
                    draws.append([-1-int(rng.integers(5)) if rng.random()<noise else rng.random()for _ in range(400)])
                    labels.append(name)
            partners.append(weights)
        if not data:continue
        seat=spot.terrain(row['m'])
        assert seat['map_hash']==row['cfg']['map']
        k,b,g=mingle30.layout(seat)
        arrays=[mingle30.local(k,g),np.array(data,'i2'),np.array(draws,'f'),np.array(raw,'i2'),np.array(partners,'f')]
        dataset.append(arrays);roll+=list(zip(ref,actual))
    assert dataset
    return dataset,np.asarray(roll,'i').T,np.asarray(labels)
def evaluate(dataset,model,width,after,arg):
    ret=[];detail=[];diff=[]
    for g,meta,u,x,models in dataset:
        n=len(meta);scores=np.zeros((n,6),'i2')
        trace=np.empty((n,400,2),'i2')
        flag=host(width).orchard30(g.ctypes.data,n,meta.ctypes.data,u.ctypes.data,x.ctypes.data,models.ctypes.data,model.ctypes.data,scores.ctypes.data,after,arg,trace.ctypes.data)
        assert 0<=flag<=max(2,n//10),(n,flag)
        delta=(x[:,:,6:8]!=trace).any((1,2))
        diff.extend(delta.tolist())
        ret.append(scores);detail.extend(meta[:,2].tolist())
    return np.vstack(ret).astype('i'),sum(diff),np.array(detail)
def main(a):
    budget(a.guard)
    dataset,(base,real),labels=inputs(a.pool,a.tag,a.maps,a.after,a.flat)
    print(len(base),'examples, recorded score %.3f dory %.3f'%(real.mean(),base.mean()))
    for name in a.name:
        root=HOME/'nets'/name
        for s,stamp in read(root/'current.json')['checkpoints'].items():
            if a.ticks and int(s)not in a.ticks:continue
            path=root/f'net{s}.npz'
            assert sha(path)==stamp
            with np.load(path)as f:width=len(f['A'])
            net={1088:straitscore30,1408:wakescore30}[width].model_read(path)
            result,changed,cuts=evaluate(dataset,net,width,a.after,a.mix)
            total=result[:,0]
            print(name+s,'gain %+d'%int((total-base).sum()),'zero %+d'%int((total==0).sum()-(base==0).sum()),
                'jam %.1f'%result[:,1].mean(),'n',int((cuts<400).sum()),'diff',changed,'ref %+d'%int((total-real).sum()),
                'by peer',*[str(k)+'%+d'%sum((total-base)[labels==k])for k in sorted(set(labels))],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('name',nargs='+')
    p.add_argument('--pool',default='chalk');p.add_argument('--after',type=int,default=0);p.add_argument('--guard',type=int,default=2150)
    p.add_argument('--mix',type=int,default=1);p.add_argument('--flat',action='store_true')
    p.add_argument('--ticks',nargs='+',type=int);p.add_argument('--maps',nargs='+',type=int,default=[9]);main(p.parse_args())
