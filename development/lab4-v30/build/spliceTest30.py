from functools import lru_cache
from pathlib import Path
import numpy as np,sys
def install(submission,args):
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import splice30 as core,router27,launch29
    @lru_cache(8)
    def nets(keys):
        result=[]
        for s in keys:
            n=s.rstrip('0123456789')
            with np.load(Path(__file__).resolve().parents[1]/'nets'/n/('net'+s[len(n):]+'.npz'))as f:
                result.append(tuple(f[k]for k in 'AaBbCc'))
        return result
    core.models=nets
    old=router27.choose;other=launch29.choose
    cfg={}
    for spec in args:
        m,n,*opts=spec.split(',')
        cfg[int(m)]=(tuple(n.split('_')),*map(float,opts))
    def room(a,z,t,p,turn):
        if 9 in cfg and len(p[0])==1216:return core.plan(a,z,t,p,turn,cfg[9])
        return other(a,z,t,p,turn)
    def hall(a,z,t,p,turn):
        if 7 in cfg and len(p[0])==880 and getattr(a,'m',7)==7 and p is router27.model(7):
            return core.plan(a,z,t,p,turn,cfg[7])
        return old(a,z,t,p,turn)
    launch29.choose=room
    router27.choose=hall
