"""Second-stage policy improvement with the last verified weights; fresh moment statistics."""
from lab27 import *
from improve27 import Search
from rollout27 import CourseSearch
from types import SimpleNamespace
NEXT={'pearl':'opalite','cotton':'fiber','iris6':'canal','lunar':'ray','heather':'ling','crag':'rock','ruby':'poppy','glint':'prism'}
def resume(name):
    a=D27/'act';p=a/name
    row=read(p/'current.json')
    cfg=row['config'].copy()
    at=max(map(int,row['checkpoints']))
    path=p/f'net{at}.npz'
    assert all(sha(p/f'net{i}.npz')==x for i,x in row['checkpoints'].items())
    out=a/NEXT[name];out.mkdir(exist_ok=True)
    seq=cfg['steps']
    if at>=seq:return
    cfg.update(load=f'{name}/net{at}.npz',out=out.name,guard=4050,
             steps=seq-at,seed=cfg['seed']+519639,lr=cfg['lr']*(1.-.82*at/seq))
    save(out/'initial.json',dict(checkpoint=sha(path),parent=sha(p/'current.json'),optimizer='restarted',prior=at,config=cfg,code=sha(__file__)))
    runner=CourseSearch if cfg['method']=='transit27' else Search
    runner(SimpleNamespace(**cfg)).train()
if __name__=='__main__':
    for name in sys.argv[1:]:resume(name)

