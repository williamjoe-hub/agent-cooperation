"""Focused development replay of nominated training-independent local teammate groups."""
from vbench30 import *
def subset(tag,cases,guard,save=True):
    bucket=collections.defaultdict(lambda:collections.defaultdict(list))
    for label in cases:
        m=int(label.split(':')[0])
        targets=label.split(':')[1:]
        path=R27/'studies/chalk/base'
        for f in path.glob(str(m)+'-*.json'):
            rec=read(f)
            if rec['group']in targets or rec['name']in targets or '*' in targets:
                bucket[m][rec['group']].append(rec['name'])
                assert rec['n']==8
                seed=rec['cfg']['seed']
    for m,group in bucket.items():
        s.getroster=lambda a,b:(m,group)
        s.fallback=pub.peers28.file
        args=argparse.Namespace(tag=tag,pool='public',maps=[m],offset=0,mod=1,family=None,groups=list(group),path='chalk',
                            n=8,seed=seed,guard=guard,light=not save)
        s.main(args)
if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('tag');cmd.add_argument('cases',nargs='+')
    cmd.add_argument('--guard',type=int,default=2400);cmd.add_argument('--light',action='store_true')
    cli=cmd.parse_args();subset(cli.tag,cli.cases,cli.guard,not cli.light)
