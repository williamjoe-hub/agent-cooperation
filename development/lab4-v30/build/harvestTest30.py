from setup30 import *
from functools import lru_cache
import zlib
@lru_cache(1)
def full(tag,m,scheme):
    folder=HOME/'tidal'/(tag+str(m))
    meta=read(folder/'model.json')
    from shelfscore30 import choose
    k=meta['board'];n=k['states']
    ticks=sorted(map(int,meta['layers']))
    layout=choose(ticks,scheme)
    data=np.empty(n*len(ticks),'u1')
    for j,t in enumerate(ticks):
        file=folder/f'a{t}.z'
        assert sha(file)==meta['layers'][str(t)]
        data[j*n:(j+1)*n]=np.frombuffer(zlib.decompress(file.read_bytes()),'u1')
    return k['si'],k['qi'],k['nv'],k['nt'],k['active'],k['boxes'],(layout*n).tolist(),data
def install(sub,args):
    import harvest30
    old=sub.Episode.act
    tag=args[0];cfg=(tag,*map(int,args[1:]))
    assert len(cfg)==6
    harvest30.fetch=full
    sub.Episode.act=lambda e,o:harvest30.play(e,o,old,cfg)
