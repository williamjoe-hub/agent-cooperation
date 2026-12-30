"""Paired screening of position and inventory based rescue responses to stalled handoffs."""
from banyanboard30 import *
from peers28 import file as peerfile

def sample(m,pool):
    histories=[];mates={};meta=[];draw=[];series=[];seen=set()
    for root in (HOME/'studies/chalk/dory',HOME/'studies/chalk/islet',V/'studies/chalk/gale',OLD/'studies/chalk/base'):
        for f in sorted(root.glob(f'{m}-*.npz')):
            if f.name in seen:continue
            base=read(f.with_suffix('.json'));style=base['group'];peer=base['name']
            if style not in pool or peer.startswith(('live64','live65','live66','live67','live70','spar')):continue
            path=peerfile(m,peer)
            if sha(path)!=base['cfg']['peer']:raise RuntimeError('peer changed '+str(path))
            with np.load(f)as ff:h=ff['tr']
            assert np.array_equal(h[...,10].sum(2),base['orders'])
            key=len(mates);mates[peer]=path;seen.add(f.name)
            for i,row in enumerate(h):
                for seed,x in zip(base['seeds'],row):
                    meta.append((i,key,400));histories.append(x);series.append(style)
                    draw.append(np.random.default_rng(seed+2-i).random(400))
    assert len(mates)<=128 and histories
    return mates,np.array(histories,'i2'),np.array(meta,'i2'),np.array(draw,'f'),np.array(series)

def find_start(x,mode,delay,supply):
    # Codes 4/5 are pot timers. A decrease above 20, a reset to 23,
    # or an actual delivery is evidence that the existing role split works.
    hot=x[:,4:6];progress=(hot[1:]!=hot[:-1])&(hot[1:]>=19)
    first=int(np.argmax(x[:,18]==0)) if x[-1,18]==0 else 400
    if mode==0:return min(400,max(delay,first+1))
    last=0
    for t in range(1,361):
        if np.any(progress[t-1])or x[t-1,10]:
            last=t
        if t<first+1 or t<delay:continue
        if mode==1 and t-last>=delay:return t
        if mode==2 and t-last>=delay and x[max(0,t-30):t,10].sum()==0:
            recent=x[t-24:t,1]//4
            if len(set(recent))<=5:return t
        if mode==3 and t-last>=delay and x[:t,10].sum()==0:return t
    return 400

def evaluate(cfg):
    budget(cfg.guard)
    m=cfg.m
    mates,hz,meta,u,group=sample(m,cfg.groups)
    root=HOME/'studies'/'banyanpub'/(str(m)+'-'+'-'.join(cfg.groups));root.mkdir(parents=True,exist_ok=True)
    ref=hz[:,:,10].sum(1)
    k,cells,g=layout(public()[m])
    side=np.isin(hz[:,0,0],list(k.feed))
    dll=host()
    assert dll.prepare24(1,k.w,len(cells),cells.ctypes.data,None,0)==2
    dll.setup25()
    w=tr.joined(tr.pad(f,len(cells))for f in mates.values())
    dll.bank24(len(mates),w.ctypes.data)
    n=len(hz)
    print('samples',n,'zero',int((ref==0).sum()),'roles',[(s,int(sum(side==s)))for s in (1,0)],flush=True)
    for key in cfg.modes:
        mode,delay=map(int,key.split('_'))
        meta[:,2]=[find_start(x,mode,delay,s)for x,s in zip(hz,side)]
        print('window',key,'activated',int((meta[:,2]<400).sum()),flush=True)
        for tag in cfg.names:
            folder=HOME/'nets'/tag
            for tick,digest in read(folder/'current.json')['checkpoints'].items():
                if cfg.ticks and int(tick)not in cfg.ticks:continue
                src=folder/f'net{tick}.npz'
                assert sha(src)==digest
                p=model_read(src)
                f=root/f'{tag}{tick}-{key}-{cfg.mix}.npz'
                if f.exists():
                    with np.load(f)as a:
                        assert str(a['digest'])==digest and np.array_equal(meta,a['meta'])and np.array_equal(a['ref'],ref)
                        out=a['out']
                else:
                    out=np.empty((n,6),'i2')
                    rc=dll.replay30(g.ctypes.data,n,meta.ctypes.data,u.ctypes.data,hz.ctypes.data,p.ctypes.data,out.ctypes.data,-1,cfg.mix,None)
                    assert 0<=rc<=n//5,(m,rc)
                    np.savez_compressed(f,out=out,digest=digest,meta=meta,ref=ref,side=side,group=group)
                y=out[:,0];d=y-ref
                print(tag+tick,key,'gain',int(d.sum()),'zero',int((y==0).sum()-(ref==0).sum()),'role',
                      [int(d[side==s].sum())for s in (True,False)],
                      'split',{str(label):[int(d[(side==s)&(group==label)].sum())for s in (True,False)]for label in sorted(set(group))},flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('m',type=int);a.add_argument('names',nargs='+');a.add_argument('--groups',nargs='+',default=['ppo','mid','hand'])
    a.add_argument('--ticks',type=int,nargs='+');a.add_argument('--modes',nargs='+',default=['0_28','1_38'])
    a.add_argument('--mix',type=int,default=1);a.add_argument('--guard',type=int,default=2360)
    evaluate(a.parse_args())

