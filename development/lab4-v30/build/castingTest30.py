def install(submission,args):
    import sys,os,numpy as np,json
    from pathlib import Path
    from functools import lru_cache
    import hashlib
    sys.path.insert(0,os.path.dirname(submission.__file__))
    import casting30 as cp
    m,gate,tick,begin,end,caution,tolerance=args
    @lru_cache(8)
    def model(name):
        head=name.rstrip('0123456789')
        root=Path(__file__).resolve().parents[1]/'nets'/head
        key=name[len(head):]
        f=root/f'net{key}.npz'
        assert json.loads((root/'current.json').read_text())['checkpoints'][key]==hashlib.sha256(f.read_bytes()).hexdigest()
        with np.load(f)as w:
            return {k:w[k]for k in w.files}
    cp.load=model
    cp.weights=lambda key:tuple(model(key)[s]for s in 'AaBbCc')
    assert not hasattr(submission.Episode,'assignmentTest30')
    submission.Episode.assignmentTest30=True
    before=submission.Episode.act
    cfg=int(begin),int(end),(tick,gate,float(caution),float(tolerance))
    def new(e,o):
        if e.surface24!=int(m):return before(e,o)
        a=cp.play(e,o,before,cfg)
        if e.assignment30.handover and e.assignment30.handover[0]==o['step']:
            e.debug26={'start30':int(o['step']),'expert':int(e.assignment30.handover[1])}
        return a
    submission.Episode.act=new
