"""Continue from verified actor checkpoints, retaining their original histories.
The Adam moments and the value network are initialized anew for this phase.
"""
from ahead27 import *
from types import SimpleNamespace
def resume(name):
    src=ACT/name
    d=read(src/'current.json');cfg=d['config']
    at=max(map(int,d['checkpoints']))
    if at>=cfg['steps']:return
    load=name+f'/net{at}.npz'
    assert sha(ACT/load)==d['checkpoints'][str(at)]
    cfg=dict(cfg);out=name+'next'
    cfg.update(out=out,load=load,seed=cfg['seed']+428175,steps=cfg['steps']-at,
        lr=round(cfg['lr']*(1-.67*at/cfg['steps']),8),ent=.009,shape_reward=.28,guard=4480)
    directory=ACT/out;directory.mkdir(exist_ok=True)
    save(directory/'source.json',dict(source=sha(src/'current.json'),model=sha(ACT/load),prior_steps=d['steps'],at=at,config=cfg,code=sha(__file__)))
    train(SimpleNamespace(**cfg))
if __name__=='__main__':
    for name in sys.argv[1:]:resume(name)
