"""Check the runtime package without the local partner or evaluation imports."""
from pathlib import Path
import sys,os,ast,json,zlib,pickle,hashlib
from types import SimpleNamespace
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import guard
sys.path.pop(0)
guard.pause()
BASE=D.parent/'base'
BUNDLE=os.getenv('TERRAIN_BUNDLE','release2')
TAG=os.getenv('TERRAIN_TAG','shore26')
RELEASE=D/BUNDLE
sys.path[:0]=[str(RELEASE),str(BASE)]
import core,dynamics,connected26,service_graph26,aisle_guard26
from work13 import area
from aisle_guard26 import critical

def audit():
    modules=[connected26,service_graph26,aisle_guard26]
    expected=json.loads((D/f'{BUNDLE}-files.json').read_bytes())
    assert set(expected)=={p.name for p in RELEASE.glob('*.py')}
    defs=0
    for m in modules:
        p=Path(m.__file__)
        assert p.parent==RELEASE
        assert expected[p.name]==hashlib.sha256(p.read_bytes()).hexdigest()
        for node in ast.walk(ast.parse(p.read_text(encoding='utf8'))):
            if isinstance(node,ast.ImportFrom):
                assert node.module in sys.stdlib_module_names or (BASE/f'{node.module}.py').is_file() or (RELEASE/f'{node.module}.py').is_file()
            if isinstance(node,ast.Import):
                for a in node.names:assert a.name in sys.stdlib_module_names or a.name=='numpy'
            if isinstance(node,ast.FunctionDef):defs+=1
            if isinstance(node,ast.Call)and isinstance(node.func,ast.Name):
                assert node.func.id not in ('open','exec','eval','__import__','compile')
        for v in vars(m).values():
            if hasattr(v,'cache_parameters')and getattr(v,'__module__',None)==m.__name__:
                size=v.cache_parameters()['maxsize']
                assert size and 1<=size<=65536
    assert not any(t in sys.modules for t in ('bench','arena','pool24','policy_lib','torch','jax','scipy'))
    print('runtime',expected,'functions',defs,flush=True)
    return expected

class Observer:
    unseen=True
    def __init__(self):
        self.generic=SimpleNamespace()
        self.count=0
    def reset_motion(self):
        self.count+=1

def stream(d,v,counters):
    k=core.kitchen(dynamics.initial(d['layout'],d['seed']))
    e=SimpleNamespace(k=k,response=Observer(),surface24=None,role=v//d['n'],active=False,exchange=[])
    ready=False
    for t,row in enumerate(d['traces'][v]):
        if not ready:
            ready=not row[9]
            continue
        o=dynamics.decode(k,row[:6],t)
        e.prior25=lambda _:row[6]
        before=e.response.count
        got=connected26.choose(e,o,lambda e,o:row[6])
        assert got==row[6] and 0<=got<=5,(d['j'],v,t,row,got)
        if area(k)<=0:assert not hasattr(e,'connected26')
        counters[0]+=1
        counters[1]+=int(e.response.count!=before)
        yield (got,e.response.count)

def cases():
    seen=set()
    for p in sorted((D/'samples'/TAG).glob('*.dat')):
        j=int(p.name[:3])
        if j<192:continue
        d=pickle.loads(zlib.decompress(p.read_bytes()))
        k=core.kitchen(dynamics.initial(d['layout'],d['seed']))
        key='terminal' if critical(k) else str(area(k))
        if key in seen or (key!='0'and d.get('skipped_no_activation')):continue
        seen.add(key)
        print('case',key,p.name,flush=True)
        yield d
        if len(seen)==5:return

def main():
    hashes=audit()
    data=list(cases())
    assert len(data)>=3
    counters=[0,0]
    base=[list(stream(d,0,counters))for d in data]
    swapped=[stream(d,0,counters)for d in data]
    for t in range(400):
        for j in reversed(range(len(data))):
            expected=base[j][t]if t<len(base[j])else None
            assert next(swapped[j],None)==expected
    assert counters[1]>=1
    result=dict(files=hashes,cases=[(d['j'],d['who'])for d in data],decisions=counters[0],overrides=counters[1],rss=guard.mem())
    (D/'audit'/f'{TAG}-isolation.json').write_text(json.dumps(result,indent=1),encoding='utf8')
    print(result,flush=True)
if __name__=='__main__':main()

