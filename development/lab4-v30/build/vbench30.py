"""Verified paired Python runs on the separate development pools, actual inference code and CPU peers."""
from setup30 import *
import spot29 as s,cover29 as pub,fnmatch,argparse,itertools,collections,importlib,functools,gc
HOOK={}
def load_model(tag):
    base,*params=tag.split('+')
    src=src30(base)
    sys.path[:0]=[str(src),str(P),str(D)]
    import submission
    assert Path(submission.__file__).parent==src
    ref=confirm(base)
    assert {f.name:sha(f) for f in src.iterdir()if f.is_file()}==ref['files']
    key=ref['archive']
    if params:
        sys.path[:0]=[str(P),str(D)]
        hook=importlib.import_module(params[0])
        if HOOK:
            assert HOOK['tag']==tag
        else:
            hook.install(submission,params[1:])
            HOOK['tag']=tag
        key+='-single-'+sha(Path(hook.__file__))+'-'+'+'.join(params)
    sys.path[:0]=[str(src),str(P),str(D)]
    return submission.Agent(src),key,src
s.WORK=HOME
s.init=load_model
s.BUILD=D
def run(a):
    if a.pool in ('chalk','rust','stove') or ',' in a.pool:
        assert a.maps
        for pool in a.pool.split(','):
            for m in a.maps:
                pub.test(a.tag,pool,m,a.groups,a.offset,a.mod,a.guard,a.light)
        return
    s.main(a)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag');q.add_argument('pool');q.add_argument('groups',nargs='*')
    q.add_argument('--maps',nargs='+',type=int);q.add_argument('--n',type=int,default=4)
    q.add_argument('--guard',type=int,default=3010);q.add_argument('--mod',type=int,default=1);q.add_argument('--offset',type=int,default=0)
    q.add_argument('--seed',type=int,default=27518177);q.add_argument('--path')
    q.add_argument('--light',action='store_true');q.add_argument('--family',type=int,nargs='+')
    run(q.parse_args())

