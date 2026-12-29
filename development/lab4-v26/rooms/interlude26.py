"""Extra frozen-policy stress test of early PPO reliability. Generate only new partner initials."""
from b26 import *
from datetime import datetime,timezone
from types import SimpleNamespace
from paired26 import paired
ROOT=W/'release'
LABEL='earlyppo'
INIT=83459271
COUNT=16
IDS=list(range(26,42))
def args(v):
    return SimpleNamespace(n=(18,22,26)[(v+v//6)%3],steps=(8,16,32,48)[(v+v//4)%4],width=(48,64,80)[((v+3)//2+v//6)%3],
                      pretrain=(9,11,13,15)[(v+v//6)%4],epochs=3,lr=.00163,guard=4200)
def freeze():
    from evidence26 import verify
    verify(ROOT)
    path=ROOT/'earlyppo_plan.json'
    assert not path.exists()
    assert not any((W/'studies'/LABEL).glob('*/*.json'))
    save(path,dict(started_utc=datetime.now(timezone.utc).isoformat(),policy=sha(ROOT/'manifest.json'),
        trials={str(v):vars(args(v))for v in IDS},n=COUNT,seed=INIT,actor_src=sha(W/'mates26.py'),protocol=sha(__file__)))
def run(mode,q):
    p=read(ROOT/'earlyppo_plan.json')
    assert p['protocol']==sha(__file__) and p['policy']==sha(ROOT/'manifest.json') and p['actor_src']==sha(W/'mates26.py')
    if mode=='summary':
        assert not os.getenv('PACKED')
        for stage in ('base','tray5'):
            assert len(list((W/'studies'/LABEL/stage).glob('9-*.json')))==len(IDS)
        paired(LABEL,'tray5',ROOT/'earlyppo.json')
        return
    if mode=='train':
        import mates26
        for v in IDS[q::2]:
            mates26.work(9,v,args(v))
        return
    assert mode in ('base','tray5')
    assert (mode=='tray5')==bool(os.getenv('PACKED'))
    if mode=='tray5':
        import chamber26
        assert Path(chamber26.__file__).parent==SRC==W/'site'
    agent=submission.Agent(SRC)
    out=W/'studies'/LABEL/mode
    out.mkdir(parents=True,exist_ok=True)
    for v in IDS[q::2]:
        if available()<4200:guard(4200)
        src=W/'partners'/f'peer_9_{v}'
        key=args(v).steps
        source=sha(src/f'net{key}.npz')
        assert source==read(src/'done.json')['checkpoints'][str(key)]
        n=f'mate{v}-{key}'
        f=out/f'9-{n}.json'
        if f.exists():continue
        wall=time.perf_counter();cpu=time.process_time()
        r,_=run_one(agent,local26,9,n,COUNT,INIT,False)
        r.update(elapsed=round(time.perf_counter()-wall,3),cpu=round(time.process_time()-cpu,3),seed=INIT,actor=source)
        save(f,r)
        print(mode,n,'complete',r['cpu'],flush=True)
if __name__=='__main__':
    guard(4200)
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)

