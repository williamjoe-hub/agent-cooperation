"""Fresh non-handoff layouts. Rebuild the two archives before re-running."""
from pathlib import Path
import sys, os, time, json, zipfile, hashlib, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
D = Path(__file__).resolve().parent
R = D.parents[1]
S = R / 'src'
sys.path.insert(0, str(S))
from arena.maps import generate
from core import kitchen, choose
from dynamics import initial, step, encode, decode
from handoff8 import Team as Base
from transpose10 import Team as Candidate
from transfer8 import eligible
import numpy as np

FAMILIES = ('open', 'ring', 'bottleneck', 'multiroom')
N = 8


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint():
    common = ('handoff8.py', 'model.npz', 'core.py', 'dynamics.py', 'team.py',
              'exact.py', 'swarmteam.py', 'transfer8.py', 'coord.py')
    with zipfile.ZipFile(R / 'base/oj.zip') as a, zipfile.ZipFile(R / 'oj.zip') as b:
        for name in common:
            assert a.read(name) == b.read(name) == (S / name).read_bytes()
        assert b.read('transpose10.py') == (S / 'transpose10.py').read_bytes()
    return dict(base=sha(R / 'base/oj.zip'), candidate=sha(R / 'oj.zip'),
                adapter=sha(S / 'transpose10.py'), script=sha(Path(__file__)),
                generator=sha(S / 'arena/maps.py'))


def jobs():
    layouts = [generate(f, 8870521 + i * 4 + j)
               for i in range(5) for j, f in enumerate(FAMILIES)]
    assert len({tuple(m['grid']) for m in layouts}) == 20
    return list(enumerate(layouts))


def test(job):
    index, spec = job
    seeds = [9014500 + index * 100 + i for i in range(N)]
    starts = [initial(spec, s) for s in seeds]
    for o in starts[1::2]:
        o['players'].reverse()
    k = kitchen(starts[0])
    with np.load(S / 'model.npz', allow_pickle=False) as weights:
        option = int(choose(k.vector, dict(weights)))
    outcomes = {}
    # Run V10 first so that this layout's transposed graph is not precomputed.
    for name, cls in (('candidate', Candidate), ('base', Base)):
        team = [cls(option) for _ in seeds]
        z = [encode(k, o) for o in starts]
        n = [0] * N
        durations = {}
        trace = [hashlib.sha256() for _ in seeds]
        for t in range(400):
            obs = [decode(k, state, t) for state in z]
            start = time.perf_counter()
            acts = [agent.pair(o) for agent, o in zip(team, obs)]
            dt = time.perf_counter() - start
            if t in (0, 1, 3, 4, 5):
                durations[t] = dt
            for i, (a, b) in enumerate(acts):
                assert 0 <= a < 6 and 0 <= b < 6
                trace[i].update(bytes((a, b)))
                z[i], r = step(k, z[i], a, b)
                n[i] += r
            if t == 4:
                opening = [h.hexdigest() for h in trace]
        outcomes[name] = dict(orders=n, first_five=opening,
                              actions=[h.hexdigest() for h in trace],
                              batch_seconds=durations)
    assert outcomes['candidate']['first_five'] == outcomes['base']['first_five']
    return dict(index=index, spec=spec, seeds=seeds, eligible=eligible(k), option=option,
                **outcomes)


def stats(rows):
    a, b = [np.array([r[name]['orders'] for r in rows]) for name in ('base', 'candidate')]
    diff = b-a
    return dict(n=a.size, base=float(a.mean()), candidate=float(b.mean()),
                total=[int(a.sum()), int(b.sum())], delta=float(diff.mean()),
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                ties=int((diff == 0).sum()), improved_maps=int((diff.sum(axis=1)>0).sum()),
                slower_maps=int((diff.sum(axis=1)<0).sum()),
                max_t5={v:max(r[v]['batch_seconds'][5] for r in rows)
                        for v in ('candidate','base')})


if __name__ == '__main__':
    assert __debug__
    fp = fingerprint()
    begin = time.perf_counter()
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = []
        for future in as_completed([pool.submit(test, job) for job in jobs()]):
            result = future.result()
            results.append(result)
            print(result['spec']['id'], stats([result])['delta'],
                  round(result['candidate']['batch_seconds'][5], 4),
                  round(time.perf_counter()-begin, 1), flush=True)
    results.sort(key=lambda r:r['index'])
    assert fp == fingerprint()
    report = dict(**fp, workers=3, batch=N, steps=400,
                  total=stats(results), eligible=sum(r['eligible'] for r in results),
                  families={f: stats([r for r in results if r['spec']['family']==f])
                            for f in FAMILIES},
                  wall=time.perf_counter()-begin, rows=results)
    (D/'stress.json').write_text(json.dumps(report, indent=1),encoding='utf8')
    print(report['total'])
