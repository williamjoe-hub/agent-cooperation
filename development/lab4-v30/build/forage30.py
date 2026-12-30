"""Measure performance by completed production stages; no fitting from evaluation games."""
from setup30 import *
from pair30 import sources
def cases(m,pools=('chalk','stove','rust'),who='dory'):
    for st in pools:
        folder=sources(st,who,m)
        if folder is None:continue
        for f in sorted(folder.glob(f'{m}-*.npz')):
            data=read(f.with_suffix('.json'))
            if data['name'].startswith(('live64','live65','live66','live67','live70')):continue
            label=data['group'] if st=='chalk'else st
            with np.load(f)as w:tr=w['tr'].reshape(-1,400,24)
            yield data['name'],label,tr
def extract(tr,base):
    # own, other; values in columns 8:10 are the inventories after this move
    a=tr[:,:,0:2];h=tr[:,:,2:4];v=tr[:,:,8:10]
    cmd=tr[:,:,6:8];where=tr[:,:,16:18]
    acts=cmd==5;moved=(a[:,1:]//4!=a[:,:-1]//4)
    faces=np.array(list(''.join(base['grid'])))
    cell=faces[where]
    change=h!=v
    fresh=lambda tile:change&(cell==tile)
    rows=[tr[:,:,10].sum(1)]
    for vals in [fresh('O'),fresh('P')&(h==3),fresh('B'),fresh('P')&(v==9),fresh('X'),fresh('W')&(v==3),
        fresh('W')&(h==3),fresh('W')&(v==5),fresh('W')&(h==5),acts&~change,
        ((~moved)&~change[:,:-1]),h==3,h==5,h==9]:
        rows.extend(vals.sum(1).T)
    for pot in (4,5):rows.extend([(tr[:,:,pot]<=20).sum(1),(tr[:,:,pot]==0).sum(1)])
    return np.stack(rows,axis=1)
def analyze(m,detail=False):
    from collections import defaultdict
    by=defaultdict(list)
    base=public()[m]
    for peer,label,tr in cases(m):by[peer if detail else label].extend(extract(tr,base))
    print(m,'n score   pullO  feed  getB  plate  serve  W+O  O->W  W+B  B->W  empty  idle  hO   hB   hS  pot1(w,r) pot2(w,r)')
    for key,values in by.items():
        a=np.mean(values,axis=0)
        print(key,len(values),' '.join('%.1f'%v for v in a))
if __name__=='__main__':
    for m in sys.argv[1:]:analyze(int(m))
