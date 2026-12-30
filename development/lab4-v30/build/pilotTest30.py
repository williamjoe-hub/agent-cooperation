def install(submission,args):
    from pathlib import Path
    import sys,numpy as np,hashlib,json
    from functools import lru_cache
    sys.path.insert(0,str(Path(submission.__file__).parent))
    import pilotage30 as a
    gate,ticks,conf,cut,*actors=args
    cfg=(gate,tuple(map(int,ticks.split('_'))),float(conf),float(cut),tuple(actors))
    @lru_cache(10)
    def load(key):
        base=key.rstrip('0123456789');suffix=key[len(base):]
        folder=Path(__file__).resolve().parents[1]/'nets'/base
        f=folder/f'net{suffix}.npz'
        assert json.loads((folder/'current.json').read_text())['checkpoints'][suffix]==hashlib.sha256(f.read_bytes()).hexdigest()
        with np.load(f)as file:return dict(file)
    a.model=load
    a.weights=lambda key:tuple(load(key)[k]for k in 'AaBbCc')
    prior=submission.Episode.act
    assert not hasattr(submission.Episode,'testPilot30')
    def test(e,o):
        if e.surface24!=9:return prior(e,o)
        act=a.act(e,o,prior,cfg)
        if e.officer30.choice:e.debug26={'start30':e.officer30.choice[0],'expert':e.officer30.choice[1]}
        return act
    submission.Episode.testPilot30=True
    submission.Episode.act=test
