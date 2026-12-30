"""Full Python comparison on pre-existing development runs with identical initial conditions."""
from spot29 import *
import spot29,duel27,peers28
def test(tag,pool,m,groups,fold,stride,guard,light):
    orig=R27/'studies'/('burn'if pool=='rust'else pool)/'base'
    specs=[read(q)for q in sorted(orig.glob(f'{m}-*.json'))]
    assert specs
    def roster(_,r):
        opts={}
        for s in specs:
            opts.setdefault(s['group'],[]).append(s['name'])
        return m,{k:w[fold::stride]for k,w in opts.items()}
    spot29.getroster=roster
    spot29.fallback=peers28.file
    for group in groups or list(roster(pool,m)[1]):
        if group not in roster(pool,m)[1]:continue
        arg=argparse.Namespace(tag=tag,pool='public',maps=[m],offset=0,mod=1,family=None,groups=[group],path=pool,
            n=specs[0]['n'],seed=specs[0]['cfg']['seed'],guard=guard,light=light)
        spot29.main(arg)
if __name__=='__main__':
    x=argparse.ArgumentParser()
    x.add_argument('tag');x.add_argument('pool');x.add_argument('maps',nargs='+',type=int)
    x.add_argument('--groups',nargs='+');x.add_argument('--fold',type=int,default=0);x.add_argument('--stride',type=int,default=1)
    x.add_argument('--guard',type=int,default=2370);x.add_argument('--trace',action='store_true')
    a=x.parse_args()
    for pool in a.pool.split(','):
        for m in a.maps:
            test(a.tag,pool,m,a.groups,a.fold,a.stride,a.guard,not a.trace)

