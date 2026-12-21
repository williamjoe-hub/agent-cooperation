"""Paired map transfer check. Run after building both release archives."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import multiprocessing as mp
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lab9 import R, V, W, Z, FAMILIES, generate, save, read, devpeer, freeze, sha, np

PEERS = ('neural', 'team', 'plain', 'direct', 'shared')
SEED = 8959121
GAMES = 2
MAPS = 6
STEPS = 400
VERSIONS = ('base', 'src')


def design():
    jobs = []
    for n in range(MAPS):
        for i, family in enumerate(FAMILIES):
            idx = len(jobs)
            m = generate(family, SEED + idx)
            partners = [PEERS[(i + n + d) % len(PEERS)] for d in (0, 2)]
            env = [9168000 + 100 * idx + e for e in range(GAMES)]
            jobs.append(dict(index=idx, spec=m, partners=partners, env=env,
                             seeds0=[s + 10000 for s in env],
                             seeds1=[s + 20000 for s in env]))
    assert len({tuple(j['spec']['grid']) for j in jobs}) == len(jobs)
    assert all(sum(p in j['partners'] for j in jobs) == MAPS * 2 for p in PEERS)
    return jobs


def files():
    # Neither the compact transition model nor the peers may vary by version.
    for name in ('dynamics.py', 'core.py', 'cross.py'):
        assert sha(R / 'base' / name) == sha(R / 'src' / name)
    sources = [Path(__file__), HERE.parent / 'lab9.py', R / 'src/arena/maps.py',
               R / 'src/dynamics.py', V / 'src/neural_partner.py', Z / 'partner6.py',
               Z / 'team.npz', W / 'build/plain.npz', W / 'build/repeat/direct.npz',
               W / 'build/repeat/shared.npz']
    from neural_partner import WEIGHTS
    sources.append(V / 'logs' / WEIGHTS)
    return dict(archives={v: freeze(R / v) for v in VERSIONS},
                inputs={p.name: sha(p) for p in sources})


def init(version):
    # Windows spawn ensures each pool imports only its own submission.
    global actor
    folder = R / version
    sys.path.insert(0, str(folder))
    from submission import Agent
    for m in ('submission', 'dynamics', 'core', 'cross', 'responder'):
        assert Path(sys.modules[m].__file__).resolve().parent == folder
    actor = Agent(folder)


def evaluate(job):
    from core import kitchen
    from dynamics import initial, encode, decode, step
    m = job['spec']
    k = kitchen(initial(m, 0))
    rows = []
    for p in job['partners']:
        peer = devpeer(p)
        for role in (0, 1):
            obs = [initial(m, s) for s in job['env']]
            for view in obs[1::2]:
                view['players'].reverse()
            states = [encode(k, x) for x in obs]
            actor.reset(job['seeds' + str(role)].copy(), role)
            peer.reset(job['seeds' + str(1-role)].copy(), 1-role)
            actions = [hashlib.sha256() for _ in states]
            scores = [0] * GAMES
            for t in range(STEPS):
                a, b = actor.act_batch(obs), peer.act_batch(obs)
                if role:
                    a, b = b, a
                for j in range(GAMES):
                    assert 0 <= a[j] < 6 and 0 <= b[j] < 6
                    actions[j].update(bytes((a[j], b[j])))
                    states[j], reward = step(k, states[j], a[j], b[j])
                    scores[j] += reward
                    obs[j] = decode(k, states[j], t+1)
            rows.append(dict(partner=p, role=role, orders=scores,
                             actions=[h.hexdigest() for h in actions]))
    return rows


def run():
    t0 = time.perf_counter()
    fingerprint = files()
    jobs = design()
    for version in VERSIONS:
        with ProcessPoolExecutor(3, mp_context=mp.get_context('spawn'), initializer=init,
                                 initargs=(version,)) as pool:
            tasks = {pool.submit(evaluate, j): j['index'] for j in design()}
            for n, task in enumerate(as_completed(tasks), 1):
                idx = tasks[task]
                jobs[idx][version] = task.result()
                print(version, n, jobs[idx]['spec']['id'],
                      round(time.perf_counter()-t0, 1), flush=True)
        assert fingerprint == files()
    save(HERE / 'pairs.json', dict(**fingerprint, games=GAMES, steps=STEPS, jobs=jobs))


def report():
    data = read(HERE / 'pairs.json')
    assert files() == {k: data[k] for k in ('inputs', 'archives')}
    assert (data['games'], data['steps']) == (GAMES, STEPS)
    records = []
    for cfg, job in zip(design(), data['jobs'], strict=True):
        assert all(job[k] == v for k, v in cfg.items())
        labels = [(p, r) for p in cfg['partners'] for r in (0, 1)]
        for (p, r), a, b in zip(labels, job['base'], job['src'], strict=True):
            assert all((x['partner'], x['role']) == (p, r) for x in (a, b))
            assert all(len(x[k]) == GAMES for x in (a, b) for k in ('actions', 'orders'))
            for g in range(GAMES):
                u, v = a['orders'][g], b['orders'][g]
                same = a['actions'][g] == b['actions'][g]
                assert not same or u == v
                records.append(dict(map=cfg['spec']['id'], family=cfg['spec']['family'],
                                    partner=p, role=r, base=u, src=v, same=same))

    def stat(rows):
        u, v = (np.array([r[k] for r in rows]) for k in VERSIONS)
        d = v-u
        return dict(n=len(rows), v8r=float(u.mean()), v9=float(v.mean()),
                    base_total=int(u.sum()), v9_total=int(v.sum()), gain=int(d.sum()),
                    delta=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                    ties=int((d == 0).sum()), zeros=[int((y == 0).sum()) for y in (u, v)],
                    identical_actions=sum(r['same'] for r in rows))

    summary = dict(archives=data['archives'], pairs=sha(HERE / 'pairs.json'),
                   total=stat(records))
    for k in ('family', 'partner', 'role', 'map'):
        summary[k] = {str(v): stat([r for r in records if r[k] == v])
                      for v in sorted({r[k] for r in records})}
    # Separate resampling per family. Each draw keeps all eight games of a map.
    rng = np.random.default_rng(286911)
    samples = np.zeros(10000)
    for f in FAMILIES:
        values = np.array([summary['map'][j['spec']['id']]['delta']
                           for j in data['jobs'] if j['spec']['family'] == f])
        assert len(values) == MAPS
        samples += rng.choice(values, size=(len(samples), MAPS)).mean(axis=1)/len(FAMILIES)
    summary['map_bootstrap_95'] = np.quantile(samples, [.025, .975]).tolist()
    assert all(x['n'] * len(FAMILIES) == len(records) for x in summary['family'].values())
    save(HERE / 'summary.json', summary)
    print(summary['total'], summary['map_bootstrap_95'])
    print({k: v['gain'] for k, v in summary['family'].items()})


if __name__ == '__main__':
    assert __debug__
    if '--summary' not in sys.argv:
        run()
    report()
