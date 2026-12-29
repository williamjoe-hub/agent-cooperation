"""Release-only pair tests with optional independent end-to-end reruns.

In replay mode, skip an old trajectory only when the observer remains silent
for both seats, so induction guarantees its actions and environment states.
A single intervention on either seat reruns both seats through the policy.
"""
from bench import *
BUNDLE=os.getenv('TERRAIN_BUNDLE', 'release2')
sys.path.insert(0, str(D / BUNDLE))
import connected26 as mod
from aisle_guard26 import critical
from work13 import area
from types import SimpleNamespace

TAG = os.getenv('TERRAIN_TAG','shore26')
sys.modules[TAG] = mod

def frozen():
    expected=json.loads((D/f'{BUNDLE}-files.json').read_text(encoding='utf8'))
    actual={p.name:sha(p) for p in (D/BUNDLE).glob('*.py')}
    assert expected==actual,(expected,actual)
    for p in actual:
        assert Path(importlib.import_module(p[:-3]).__file__).parent==D/BUNDLE
    def prior(e,o):
        return o
    for e in (SimpleNamespace(surface24=1),
              SimpleNamespace(surface24=None,response=SimpleNamespace(unseen=False)),
              SimpleNamespace(surface24=None,response=SimpleNamespace(unseen=True),active=True),
              SimpleNamespace(surface24=None,response=SimpleNamespace(unseen=True),active=False,k=SimpleNamespace(bridge=True))):
        token=object()
        assert mod.choose(e,token,prior) is token
        assert not hasattr(e,'connected26')
    print(audit_zip(),actual,guard.mem(),flush=True)

class Triggered(Exception):
    pass

class Response:
    unseen=True
    def reset_motion(self):
        raise Triggered()

class Quiet:
    surface24=None
    active=False
    response=Response()
    def __init__(self,k,i):
        self.k=k
        self.role=i
    def prior25(self,o):
        raise Triggered()

def activated(k,d):
    if area(k)==3 and critical(k):
        return True
    for v,tr in enumerate(d['traces']):
        e=Quiet(k,v//d['n'])
        ready=False
        for t,row in enumerate(tr):
            if not ready:
                if not row[9]:
                    ready=True
                continue
            assert not row[9]
            o=decode(k,row[:6],t)
            try:
                a=mod.choose(e,o,lambda e,o:row[6])
            except Triggered:
                return True
            assert row[6]==a
    return False

def match(a,b):
    assert a['scores']==b['scores'],(a['j'],a['who'],a['scores'],b['scores'])
    for v,(tr,old) in enumerate(zip(a['traces'],b['traces'])):
        assert len(tr)==len(old)==400
        for t,(row,prev) in enumerate(zip(tr,old)):
            assert row[:10]==prev[:10],(a['j'],a['who'],v,t,row,prev)

def work(jobs,peers,n,fresh=False):
    frozen()
    agent=submission.Agent(BASE)
    started=time.perf_counter()
    for j in (json.loads((D/'audit'/'probes26.json').read_bytes())['ids'] if jobs=='probes' else ranges(jobs)):
        safe()
        k=core.kitchen(make(j,n)[0][0])
        for key in peers.split(','):
            safe()
            who=partner(j,key)
            src=samplefile(j,who,n,CONTROL)
            if not src.exists():
                raise FileNotFoundError(src)
            d=read(src)
            dst=samplefile(j,who,n,TAG)
            if dst.exists():
                r=read(dst)
            elif not activated(k,d):
                r={**d,'tag':TAG,'skipped_no_activation':True}
                write(dst,r)
            else:
                r=run(agent,j,who,n,TAG)
            if fresh:
                full=run(agent,j,who,n,TAG,fresh=True,extra='-fresh')
                match(r,full)
                r=full
            print(j,who,'full' if fresh else 'same' if r.get('skipped_no_activation') else 'replay',
                  d['scores'],r['scores'],round(r['decision'],3),round(r['peak'],3),
                  round(time.perf_counter()-started,1),guard.mem(),flush=True)
        purge()
if __name__=='__main__':
    work(sys.argv[1],sys.argv[2],int(sys.argv[3]),'fresh'in sys.argv[4:])



