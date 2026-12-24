"""Repeat the slowest condition on a separate logical CPU, keeping identical starts."""
from pinned17 import *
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
    digest=freeze(R/'fast/src')
    validate(summary,freeze(R/'src'))
    assert digest==read(R/'logs/speed.json')['archive']
    harness=load_harness()
    row=max(summary['rows'],key=lambda r:r['act_seconds'])
    spec=next(m for m in summary['maps']if m['id']==row['map'])
    job=(log.stem,sha(log),spec,row,['act_seconds','max_batch_seconds'])
    with TemporaryDirectory() as t:
        with ZipFile(R/'fast/oj.zip')as z:z.extractall(t)
        result=harness.replay(Path(t).resolve(),job,HORIZON,os.environ.copy())
    assert result['orders_verified'] and digest==freeze(R/'fast/src')
    save(R/'logs/rapid.json',dict(archive=digest,script=sha(Path(__file__)),limits=LIMITS,result=result))
