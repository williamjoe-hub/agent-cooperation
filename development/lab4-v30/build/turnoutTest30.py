from functools import lru_cache
from pathlib import Path
import numpy as np,sys
def install(submission,args):
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import turnout30 as core
    @lru_cache(4)
    def models(keys):
        out=[]
        for tag in keys:
            name=tag.rstrip('0123456789')
            with np.load(Path(__file__).resolve().parents[1]/'nets'/name/('net'+tag[len(name):]+'.npz'))as z:
                out.append(tuple(z[k]for k in 'AaBbCc'))
        return out
    core.models=models
    old=submission.Episode.act
    m=int(args[0]);netkeys=tuple(args[1].split('_'));params=[.014,0.,1.,0.,4,15,393,2,0.,0.]
    for i,v in enumerate(args[2:]):params[i]=float(v)
    def act(e,o):
        if e.surface24==m:return core.select(e,o,old,(netkeys,*params))
        return old(e,o)
    submission.Episode.act=act

