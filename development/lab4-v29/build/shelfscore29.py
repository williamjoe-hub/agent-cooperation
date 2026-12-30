"""Paired transfer tests on development-only handoff trajectories."""
from supply29 import *
def actors(m,study):
    if study=='dev':
        files=sorted((WORK/'studies/dev/gale').glob(f'{m}-w-*.json'))
    else:
        files=sorted((R27/'studies/isledev/base').glob(f'{m}-live*.json'))
    sheets=[read(q)for q in files]
    idx=int(sheets[0]['m'])
    spec=terrain(idx);w=len(spec['grid'][0])
    ids=[];hist=[];uniforms=[];sides=[];paths=[];ticks=[]
    for r,(doc,path) in enumerate(zip(sheets,files)):
        name=doc['name']
        if study=='dev':
            tick=int(name[2:]);file=target(idx)/f'net{tick}.npz'
        else:
            v,t=name[4:].split('-');tick=int(t)
            file=D26/'partners'/f'peer_{idx}_{v}'/f'net{t}.npz'
        assert doc['m']==idx and doc['cfg']['peer']==sha(file) and doc['cfg']['map']==spec['map_hash']
        paths.append(file)
        trace=np.load(path.with_suffix('.npz'))['tr']
        assert np.array_equal(trace[:,:,:,10].sum(2),doc['orders'])
        for i in (0,1):
            for k,seed in enumerate(doc['seeds']):
                ids.append([i,r,400]);sides.append(trace[i,k,0,0]//4%w<w//2)
                hist.append(trace[i,k]);ticks.append(tick)
                uniforms.append(np.random.default_rng(seed+2-i).random(400))
    h=np.array(hist,'i2');u=np.array(uniforms,'f')
    return config(spec,paths),np.array(ids,'i2'),h,u,np.array(sides,'i'),np.array(ticks,'i')
def work(args):
    dll=engine()
    for study in args.studies:
        root=WORK/'studies'/'quay'/study;root.mkdir(exist_ok=True,parents=True)
        for m in (range(4,40,5)if study=='dev'else range(53,133,5)):
            budget(2180)
            kit,ids,hz,u,side,tick=actors(m,study)
            n=len(ids);base=hz[:,:,10].sum(1)
            activate(dll,kit)
            on=hz[:,:,19]==7;first=np.where(on.any(1),np.argmax(on,1),400)
            op=np.where(hz[:,-1,18]==0,(hz[:,:,18]==0).argmax(1)+1,400)
            prefix=root/f'{m}_base.npz'
            if not prefix.exists():np.savez_compressed(prefix,side=side,tick=tick,first=first,op=op,base=base)
            end=np.zeros((n,6),'i2');deltas=[]
            for name in args.nets:
                if name in ('stock','dish'):
                    paths=[BASE/'src'/f'inlet26_{name}.npz'];steps=[0];targetside=int(name=='stock')
                else:
                    obj=read(BUILD/'nets'/name/'current.json')
                    steps=[int(i) for i in obj['checkpoints'] if int(i)>0 and (not args.at or int(i)in args.at)]
                    paths=[BUILD/'nets'/name/f'net{t}.npz'for t in steps]
                    targetside=obj['config']['m']
                for path,t in zip(paths,steps):
                    vec=tr.joined(get_net(path))
                    for at in args.times:
                        dest=root/f'{m}_{name}_{t}_{at}.npz'
                        if dest.exists():continue
                        ids[:,2]=np.where(side==targetside,np.maximum(at,op)if at else first,400)
                        ret=dll.replay29(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,vec.ctypes.data,end.ctypes.data,None,0)
                        assert 0<=ret<8,(m,t,ret)
                        assert np.all(base[side!=targetside]==end[side!=targetside,0])
                        change=end[:,0]-base
                        np.savez_compressed(dest,ref=sha(path),delta=change,res=end,ids=ids)
                        deltas.append((int(change.sum()),name,t,at))
            if deltas:print(study,m,n,'active',sum(first<400),'orders',sum(base),'best',max(deltas),'tested',len(deltas),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('nets',nargs='+')
    p.add_argument('--studies',nargs='+',default=['dev','isledev'])
    p.add_argument('--times',nargs='+',type=int,default=[0])
    p.add_argument('--at',nargs='+',type=int)
    work(p.parse_args())

