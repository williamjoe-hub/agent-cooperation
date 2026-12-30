"""A larger curriculum with separate evaluation geometries. No scores used in creating the split."""
from setup30 import *
import world29 as prev
from world29 import terrain,signature
import argparse,collections
ROOT30=HOME/'islands'
def plan():
    exclude=set()
    def note(board):
        if 'grid' in board:exclude.add(signature(board['grid']))
    for q in public():note(q)
    # Use only geometry to enforce separation, independent of partner weights or scores.
    for f in R27.joinpath('logs').glob('*-locked.json'):
        for q in read(f)['maps']:note(q)
    for q in read(BUILD/'layouts.json'):note(terrain(q['m']))
    for j in range(48):note(terrain(2170+5*j+(1,2,4,0)[j%4]))
    for root in (D26/'partners',OLDB/'partners'):
        for f in root.glob('*/done.json'):
            g=read(f).get('spec',{})
            if g:note(g)
    order=[];seed=812369
    rng=np.random.default_rng(seed)
    for label,base,counts in [('train',21200,[40,40,80,56,104]),('check',26500,[10,10,16,12,24])]:
        todo=[[j for j,size in enumerate(counts) if size>t]for t in range(max(counts))]
        idx=0
        for j in range(len(todo)):
            for k in rng.permutation(todo[j]):
                k=int(k)
                while True:
                    m=base+idx*5+k;idx+=1
                    spec=terrain(m);key=signature(spec['grid'])
                    if key not in exclude:break
                exclude.add(key)
                style=(j*5+3*k+int(label=='check'))%len(prev.PROFILES)
                order.append(dict(m=m,family=spec['family'],grid=spec['map_hash'],style=style,split=label))
    return order

def target(m):return ROOT30/str(m)
def manifest():return ROOT30/'maps.json'
def rows(split='train',families=(4,2,0,1,3)):
    return [q for q in read(manifest())if q['split']==split and q['m']%5 in families]
def peers(m):
    root=target(m);ref=read(root/'done.json')
    assert ref['config']['map']==m
    result=[]
    for j,digest in ref['checkpoints'].items():
        path=root/f'net{j}.npz'
        assert sha(path)==digest
        result.append(path)
    return result
def run(cfg):
    if cfg.init:
        assert not manifest().exists()
        save(manifest(),plan())
        print(collections.Counter((q['split'],q['family'])for q in read(manifest())))
        return
    prev.target=target
    # Independent learner seeds, batch sizes and difficulty. Include imitated, intermediate and final peers.
    prev.PROFILES=[
        (15,12,56,112,.994,.52,.017,.00161),
        (9,10,64,128,.996,.66,.017,.00169),
        (6,12,48,144,.99,.83,.020,.00172),
        (23,14,64,112,.992,.35,.015,.00138),
        (12,14,48,112,.994,.63,.017,.00147),
        (4,10,48,160,.993,.68,.019,.00184),
        (16,12,72,128,.994,.59,.016,.00145)]
    source=sha(Path(__file__));layout=sha(manifest())
    for row in read(manifest())[cfg.offset:cfg.end:cfg.stride]:
        budget(cfg.guard)
        prev.train(row)
        dest=target(row['m'])
        desc=read(dest/'done.json')
        assert desc['split']==row['split']
        provenance=dict(source=source,maps=layout,result=sha(dest/'done.json'))
        if (dest/'record.json').exists():assert read(dest/'record.json')==provenance
        else:save(dest/'record.json',provenance)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--init',action='store_true')
    for name,default in dict(guard=2680,offset=0,end=392,stride=1).items():cli.add_argument('--'+name,type=int,default=default)
    run(cli.parse_args())
