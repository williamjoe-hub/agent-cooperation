"""Convert a policy into individual work styles, keeping byte-level provenance."""
from setup30 import *
from dialmix30 import imprint,folded
import argparse
def convert(source,destination,tick):
    root=HOME/'nets'/source
    path=root/f'net{tick}.npz'
    ol=read(root/'current.json')
    assert sha(path)==ol['checkpoints'][str(tick)]
    assert any(k.endswith('dialmix30.py')for k in ol['code'])
    params=np.load(path)
    assert params['A'].shape==(1664,192)
    place=HOME/'nets'/destination;place.mkdir(exist_ok=True,parents=True)
    g={'program':memo([P/'dialstage30.py',P/'dialmix30.py']),'source':source,'checkpoints':{},'ancestors':{}}
    if (place/'current.json').exists():
        g=read(place/'current.json')
        assert g['source']==source
    rng=np.random.default_rng(43)
    x=rng.uniform(-.8,.8,(100,1664)).astype('f')
    for role in range(6):
        idx=tick*10+role
        net=folded(params,role)
        xx=x.copy();xx[:,1632:]=imprint(role)
        err=np.abs((x.astype('d')@net['A']+net['a'])-(xx.astype('d')@params['A']+params['a'])).max()
        assert err<2e-5,err
        f=place/f'net{idx}.npz'
        if str(idx)in g['checkpoints']:
            assert sha(f)==g['checkpoints'][str(idx)]
        else:
            assert not f.exists()
            np.savez_compressed(f,**net);g['checkpoints'][str(idx)]=sha(f)
    g['ancestors'][str(tick)]=sha(path)
    save(place/'current.json',g)
    print(source,tick,'folded styles',tick*10,'to',tick*10+5,'role norm',round(float(np.linalg.norm(params['A'][1632:])),4))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('dest');a.add_argument('ticks',type=int,nargs='+')
    cfg=a.parse_args();budget(2160)
    for tick in cfg.ticks:convert(cfg.source,cfg.dest,tick)

