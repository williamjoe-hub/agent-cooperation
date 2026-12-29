"""Independent cross-play peers. No held-out checkpoint enters response training."""
from lab24 import *
import argparse, probe as ph, fixed, adjust
ph.TAGS={9:R/'base',22:R/'base',24:R/'src'}
ph.R=R
PG_MAPS=(0,1,3,4,5,6,7,9)
PG_TRIALS={1:'dev',2:'dev',3:'holdout',4:'holdout',5:'holdout',6:'test',7:'test',8:'test'}
PG_TRIALS.update({i:'local_development'for i in range(31,49)})
def fit(job):
    assert 31<=job[1]<=48
    m,g=job
    dest=pgroot(f'24_{g}');dest.mkdir(exist_ok=True,parents=True)
    fixed.D=adjust.D=dest
    fixed.N,fixed.EPOCHS,adjust.N,adjust.UPDATES={0:(38,27,20,14),1:(46,34,22,30),2:(27,21,16,11)}[(g-1)%3]
    fixed.W=(64,72,80,80,96)[(g+m)%5] if g%4==2 else 80
    if not(dest/f'map{m}.npz').exists():fixed.train(m,5385017+g*35357)
    if not(dest/f'rl{m}.npz').exists():adjust.fit(m,7192187+g*15527)
    path=dest/f'rl{m}.json'
    r=read(path);s=sha(path.with_suffix('.npz'))
    assert r['archive']==s and r['init']==sha(dest/f'map{m}.npz')
    print(m,g,'completed',flush=True)
    return dict(map=m,trial=g,group=PG_TRIALS[g],script=sha(__file__),weights=s,init=r['init'],detail=sha(path),updates=r['updates'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trials',type=int,nargs='+')
    p.add_argument('--maps',type=int,nargs='+',default=list(PG_MAPS));p.add_argument('--jobs',type=int,default=1)
    c=p.parse_args()
    assert freeze(R/'base')==ANCHOR
    jobs=[(m,g) for g in c.trials for m in c.maps]
    if c.jobs==1:data=list(map(fit,jobs))
    else:
        with ProcessPoolExecutor(c.jobs)as pool:data=list(pool.map(fit,jobs))
    save(D/'validation'/('panel-'+'-'.join(map(str,c.trials))+'.json'),data)
    print('complete',len(data),flush=True)


