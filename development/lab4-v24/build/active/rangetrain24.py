"""Create a from-scratch population for translated kitchen layouts."""
from gym24 import *
import ppo24
from types import SimpleNamespace
def board(j):
    return generate(['open','ring','bottleneck','multiroom'][j%4],6052991+1973*j)
def cfg(j):
    return SimpleNamespace(out='range',steps=128,n=28,epochs=3,mb=896,width=64,rate=.00235)
def replicate(j):
    return 9+j%3
def main(ids):
    desc={j:board(j)for j in ids}
    assert len(set(tuple(s['grid'])for s in desc.values()))==len(ids)
    ppo24.public=lambda:desc
    for j in ids:
        k=replicate(j)
        p=HERE/'range'/f'peer_{j}_{k}';p.mkdir(parents=True,exist_ok=True)
        info=dict(layout=desc[j],gen=sha(__file__),study='development'if j<256 else 'blind')
        if (p/'layout.json').exists():assert info==read(p/'layout.json')
        else:save(p/'layout.json',info)
        ppo24.train(j,k,cfg(j))
if __name__=='__main__':
    main([int(k)for k in sys.argv[1:]]or list(range(24))+list(range(256,280)))

