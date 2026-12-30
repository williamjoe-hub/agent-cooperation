"""Evaluate a causal switch into an imitation-specialized partner policy on development data."""
from orchard30 import *
from setup30 import *
TICKS=np.array([11,15,21,29,38,52,67,82])
def cuts(y,after,level):
    bc=y[...,1]
    safe=(y[...,10]>=np.maximum(3,.12*TICKS))&(y[...,11]==0)&(y[...,13]==0)&~np.isin(y[...,14],[17,31])
    if level>1:
        # Require two successive decisions or a nearly certain observation.
        now=level-1.
        prior=np.zeros_like(bc)
        prior[:,1:]=bc[:,:-1]
        agree=(bc>=now)&(prior>.76)&(y[...,6]>.72)
        active=(agree|((bc>.985)&(y[...,6]>.92)))&(TICKS>=after)&(TICKS<82)&safe
    else:active=(bc>=level)&(TICKS>=after)&(TICKS<82)&safe
    return np.where(active,TICKS,400).min(-1)
def main0(a):
    budget(a.guard)
    dataset,(base,real),labels=inputs('chalk','dory',[a.map],0,True)
    assert (base==real).all()
    raw=[]
    for path in sorted((HOME/'studies/ripe').glob(f'dory_chalk_{a.map}-*.npz')):
        if path.stem.split('-',1)[1]not in spot.BC:continue
        with np.load(path)as z:raw.append(z['y'].reshape(-1,8,16))
    raw=np.vstack(raw)
    assert len(raw)==len(base)
    print('base',len(base),base.mean())
    index={k:labels==k for k in sorted(set(labels))}
    root=HOME/'nets'/a.actor
    for cutoff in a.levels:
        tick=cuts(raw,a.after,cutoff)
        dataset[0][1][:,2]=tick
        print('cut',cutoff,'starts',collections.Counter(map(int,tick)))
        for s,stamp in list(read(root/'current.json')['checkpoints'].items()):
            if int(s)<a.low or a.ticks and int(s)not in a.ticks:continue
            path=root/f'net{s}.npz';assert sha(path)==stamp
            with np.load(path)as f:width=len(f['A'])
            net={1088:straitscore30,1408:wakescore30}[width].model_read(path)
            rs,_,_=evaluate(dataset,net,width,0,a.mix)
            diff=rs[:,0]-base
            print(a.actor+s,cutoff,'gain %+d'%diff.sum(),'zero %+d'%((rs[:,0]==0).sum()-(base==0).sum()),
                  'role',*[int(diff[dataset[0][1][:,0]==k].sum())for k in range(2)],'peer',*[int(diff[ix].sum())for ix in index.values()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('map',type=int);p.add_argument('actor')
    p.add_argument('--levels',type=float,nargs='+',default=[.91]);p.add_argument('--after',type=int,default=21)
    p.add_argument('--ticks',type=int,nargs='+');p.add_argument('--low',type=int,default=0)
    p.add_argument('--guard',type=int,default=2390);p.add_argument('--mix',type=int,default=1)
    main0(p.parse_args())
