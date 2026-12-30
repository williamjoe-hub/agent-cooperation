"""Screen learned handoff policies using the same moves, starts and partner draws up to the cut."""
from banyanboard30 import *
from worldscore29 import data
def measure(cfg):
    boards=HOME/'studies'/'banyandory';boards.mkdir(parents=True,exist_ok=True)
    dll=host()
    nets={}
    for tag in cfg.names:
        root=HOME/'nets'/tag
        info=read(root/'current.json')
        for key,digest in info['checkpoints'].items():
            if cfg.ticks and int(key) not in cfg.ticks:continue
            f=root/f'net{key}.npz';assert digest==sha(f)
            nets[tag+key]=model_read(f),digest
    summary=collections.defaultdict(list)
    for r in range(4,40,5):
        budget(cfg.guard)
        m,spec,k,partners,hz,idx,rng=data('dev',r)
        hz=[]
        for peer in partners:
            f=HOME/'studies/dev/dory'/f'{r}-w-{peer.stem[3:]}.json'
            ref=read(f)
            bl=read(HOME.parent/'lab4-v29/studies/dev/gale'/f.name)
            assert ref['seeds']==bl['seeds'] and ref['cfg']['peer']==sha(peer)
            with np.load(f.with_suffix('.npz'))as t:
                raw=t['tr']
                assert np.array_equal(raw[...,10].sum(2),ref['orders'])
                hz.append(raw.reshape(-1,400,24))
        hz=np.ascontiguousarray(np.concatenate(hz),'i2')
        k,board,g=layout(spec);n=len(idx)
        assert dll.prepare24(1,k.w,len(board),board.ctypes.data,None,0)==2
        dll.setup25();w=tr.joined(tr.pad(f,len(board))for f in partners)
        dll.bank24(len(partners),w.ctypes.data)
        ref=hz[:,:,10].sum(1);side=np.isin(hz[:,0,0],np.array(sorted(k.feed)))
        for tick in cfg.begins:
            meta=np.ascontiguousarray(idx,'i2')
            mode=hz[:,:,19]==7;op=mode.argmax(1);op[~mode.any(1)]=400
            meta[:,2]=np.maximum(tick,op)
            for tag,(p,digest)in nets.items():
                f=boards/f'{r}-{tag}-{tick}-{cfg.mix}.npz'
                if f.exists():
                    with np.load(f)as d:
                        assert str(d['digest'])==digest and np.array_equal(d['meta'],meta)
                        out=d['res']
                else:
                    out=np.empty((n,6),'i2')
                    rc=dll.replay30(g.ctypes.data,n,meta.ctypes.data,rng.ctypes.data,hz.ctypes.data,p.ctypes.data,out.ctypes.data,-1,cfg.mix,None)
                    assert 0<=rc<=n//4,(m,rc)
                    np.savez_compressed(f,digest=digest,meta=meta,res=out,base=ref,side=side)
                summary[tag,tick].extend(zip(out[:,0],ref,side,idx[:,1],np.full(n,r)))
    for (tag,tick),values in summary.items():
        y,b,side,id,r=np.array(values).T
        print(tag,tick,'base',round(float(b.mean()),3),'new',round(float(y.mean()),3),'n',len(y),
            'gain',int((y-b).sum()),'zeros',int((y==0).sum()),'split by supplier vs cook',
            [int((y-b)[side==j].sum())for j in (1,0)],'peer',[int((y-b)[id==j].sum())for j in sorted(set(id))],
            'maps',[int((y-b)[r==j].sum())for j in sorted(set(r))],flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('names',nargs='+');arg.add_argument('--ticks',nargs='+',type=int);arg.add_argument('--begins',nargs='+',type=int,default=[24])
    arg.add_argument('--mix',type=int,default=1);arg.add_argument('--guard',type=int,default=2420)
    measure(arg.parse_args())

