"""Repeat the slowest condition on a separate logical CPU, keeping identical starts."""
from pinned18 import *
if __name__=='__main__':
    if os.name=='nt':
        import ctypes as c
        k=c.windll.kernel32
        proc=c.c_void_p(-1)
        mask,system=c.c_size_t(),c.c_size_t()
        assert k.GetProcessAffinityMask(proc,c.byref(mask),c.byref(system))
        bits=[1<<i for i in range(64)if (1<<i)&mask.value]
        if len(bits)>=6:assert k.SetProcessAffinityMask(proc,c.c_size_t(sum(bits[2:-2])))
    log=R/'logs/src-fresh.json'
    summary=read(log)
    digest=freeze(R/'src')
    validate(summary,digest)
    harness=load_harness()
    row=max(summary['rows'],key=lambda r:r['act_seconds'])
    spec=next(m for m in summary['maps']if m['id']==row['map'])
    job=(log.stem,sha(log),spec,row,['act_seconds','max_batch_seconds'])
    with TemporaryDirectory() as t:
        with ZipFile(R/'oj.zip')as z:z.extractall(t)
        result=harness.replay(Path(t).resolve(),job,HORIZON,os.environ.copy())
    assert result['orders_verified'] and digest==freeze(R/'src')
    save(R/'logs/recheck.json',dict(archive=digest,script=sha(Path(__file__)),limits=LIMITS,result=result))
