def install(submission,args):
    import sys,os,numpy as np
    from pathlib import Path
    from functools import lru_cache
    sys.path.insert(0,os.path.dirname(submission.__file__))
    import counterpoint30 as cp,vendor30
    m,gate,begin,end,tolerance,*names=args
    @lru_cache(12)
    def model(name):
        head=name.rstrip('0123456789')
        with np.load(Path(__file__).resolve().parents[1]/'nets'/head/('net'+name[len(head):]+'.npz'))as w:
            return {k:w[k]for k in w.files}
    vendor30.model=model
    cp.weights=lambda key:tuple(model(key)[s]for s in 'AaBbCc')
    assert not hasattr(submission.Episode,"crew30")
    submission.Episode.crew30=True
    before=submission.Episode.act
    cfg=gate,int(begin),int(end),float(tolerance),tuple(names)
    def new(e,o):
        if e.surface24!=int(m):return before(e,o)
        a=cp.play(e,o,before,cfg)
        if getattr(e.duoRelay30,'handover',None)and e.duoRelay30.handover[0]==o['step']:
            e.debug26={'start30':int(o['step']),'expert':e.duoRelay30.handover[1]}
        return a
    submission.Episode.act=new

