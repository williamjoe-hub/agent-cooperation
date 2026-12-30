"""Additional independent seeds for public opponents. Only local development."""
from vbench30 import *
import peers28
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag')
    q.add_argument('m',type=int)
    q.add_argument('--groups',nargs='+',default=['rule'])
    q.add_argument('--n',type=int,default=32)
    q.add_argument('--seed',type=int,default=164520597)
    q.add_argument('--guard',type=int,default=3620)
    q.add_argument('--path',default='oasis')
    q.add_argument('--reserve',type=int,default=1630)
    q.add_argument('--light',action='store_true')
    args=q.parse_args()
    m=args.m
    ref=[read(f)for f in sorted((R27/'studies/chalk/base').glob(f'{m}-*.json'))]
    data=collections.defaultdict(list)
    for row in ref:data[row['group']].append(row['name'])
    assert all(data[k] for k in args.groups)
    s.getroster=lambda pool,r:(m,data)
    s.fallback=peers28.file
    guard(args.guard)
    s.budget=lambda q:guard(args.reserve)if available()<args.reserve else None
    for group in args.groups:
        s.main(argparse.Namespace(tag=args.tag,pool='public',maps=[m],offset=0,mod=1,family=None,groups=[group],path=args.path,
            n=args.n,seed=args.seed,guard=args.guard,light=args.light))
