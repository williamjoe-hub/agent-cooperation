from pathlib import Path
W=Path(__file__).resolve().parent;BUILD=W.parents[1]/'lab4-v25'/'build'
s=(BUILD/'parity25.py').read_text().replace('from drive25 import *','from train26 import *')
s=s.replace("a=ctor(k,z,i)","a=ctor(k,z,i);a.strong=method.startswith('rule')").replace("save(R/'logs'","save(W/'logs'")
Path('parity26.py').write_text(s)
s=(BUILD/'relaymates.py').read_text().replace('from lab25 import *','from b26 import *')
s=s.replace("D/'partners'","W/'partners'").replace("D/'relaymates.py'","W/'mates26.py'").replace('37648283+','72662897+').replace('def terrain(m):','def terrain(m):\n    assert m==9')
s=s.replace('guard(args.guard-420)','guard(args.guard)').replace('available()<args.guard-700','available()<args.guard').replace('default=2400','default=3600')
s=s.replace('start=time.perf_counter()','start=time.perf_counter();cpu=time.process_time()').replace('seconds=round(time.perf_counter()-start,3)','cpu=round(time.process_time()-cpu,3),seconds=round(time.perf_counter()-start,3)')
Path('mates26.py').write_text(s)
s=Path('b26.py').read_text()
if 'def local26' not in s:
    s=s.replace("rulelist=list(RULES)",'''rulelist=list(RULES)
import bench25
def file(m,n):
    if n.startswith("mate"):
        g,h=n[4:].split('-')
        return W/'partners'/f'peer_{m}_{g}'/f'net{h}.npz'
    return orig(m,n)
orig=bench25.file
bench25.file=file
def local26(n,m,seeds,i):
    if n.startswith("bc_"):
        sys.path.append(str(V))
        import hold24
        sys.path[:0]=[str(W),str(SRC)]
        peer=hold24.peer(n[3:]);peer.reset(seeds,i)
        return peer
    return Local(n,m,seeds,i)''').replace('run_one(agent,Local','run_one(agent,local26')
    Path('b26.py').write_text(s)

