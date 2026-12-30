def install(submission,args):
    import sys,os
    sys.path.insert(0,os.path.dirname(submission.__file__))
    import launch29 as L
    assert os.path.dirname(submission.__file__)==os.path.dirname(L.__file__)
    from functools import lru_cache
    from pathlib import Path
    key,cut,until,reply=args[:4]
    L.SETTINGS[9]=(key,int(cut),int(until),11,int(reply))
    original=L.policy
    @lru_cache(12)
    def pick(m,name):
        if name.startswith('amber'):
            return L.load(Path(__file__).resolve().parents[1]/'nets'/'amber'/('net'+name[5:]+'.npz'))
        return original(m,name)
    L.policy=pick
    if len(args)>4:
        delay=int(args[4])
        before=L.ready
        L.ready=lambda w,t,v: (v!=6 or t>=delay) and before(w,t,v)

