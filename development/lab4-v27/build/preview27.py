"""Apply the online observer to an untouched baseline prefix and replay interactive continuations."""
from observe27 import *
from router27 import eligible,POLICIES
from fork27 import Roller

def times(m,version,study='chalk'):
    d=openfile(m,study)
    f=d['f'];x=d['x'];q=d['q']
    new=predict(x,bank(D27/'listen27.npz'))
    go=np.full(len(f),400,'i')
    for ix in range(len(f)):
        for j,t in enumerate(TICKS):
            if t<21 or t>52 or f[ix,j,3]:continue
            if eligible(m,t,q[ix,j],new[ix,j],f[ix,j,1],f[ix,j,2],version):
                go[ix]=t;break
    return go,d['g'],d['peer']

def hit(m,v,game,net=None):
    x,g,ids=times(m,v)
    take=len(game.base)
    assert (g[:take]==game.group).all()
    assert np.array_equal(ids[:take],np.take(game.names,game.ids[:,1]))
    w=x[:take]
    name,at,shake=POLICIES[m] if net is None else net
    stats=game.test(name,at,w,shake)
    out=ROOT/'replay'/'gated'/f'{m}_{name}_{at}_{v}_{shake}.npz'
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,stats=stats,base=game.base,group=game.group,start=w,roles=game.ids[:,0],mask=x,tags=g,warm=ids)
    gain=stats[:,0]-game.base
    print(m,'config',v,'net',at,'g',gain.sum(),'zero',sum(stats[:,0]==0)-sum(game.base==0),*[a+' '+str(sum(gain[game.group==a]))+'/'+str(sum((g==a)&(x<400)))for a in game.spans], 'bc',int(sum((g=='bc')&(x<400))),'rule',int(sum((g=='rule')&(x<400))),flush=True)

if __name__=='__main__':
    guard(3970)
    for m in map(int,sys.argv[1:]):
        game=Roller(m)
        hit(m,1,game)
        hit(m,2,game)
