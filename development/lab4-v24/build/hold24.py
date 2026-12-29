"""Frozen test actors, trained on a separate terrain and seed stream before model selection."""
from lab24 import *
from lab23 import frozen
from lab24 import D,R
NAMES = ('plum', 'tulip', 'orchid')
TRAIN = (10025632, 10025711)
TEST = (11573081, 11573193)
OPTIONS = (0, 3, 5, 2, 4, 1, 2, 0, 4, 5)


def layouts():
    return public() + [dict(generate(f, s), split='new') for f in FAMILIES for s in TEST]


def training_maps():
    return public() + [generate(f, s) for s in TRAIN for f in FAMILIES]


def peer(name):
    if name not in NAMES:
        return localpeer(name)
    if name != 'orchid':
        return frozen(name, D)
    from neural_partner import Neural
    p = D / 'orchid.npz'
    meta = read(D / 'orchid.json')
    assert sha(p) == meta['weights']
    cfg = meta['config']
    return Neural(p, cfg['temperature'], cfg['noise'])


def config(n):
    return dict(teacher=NAMES[n], seed=73488432 + n * 21233,
                width=[[80, 56], [88, 64], [80, 48]][n],
                epochs=[21, 22, 24][n], nav=['distance', 'pose', 'direct'][n],
                noise=[.044, .052, .034][n], temperature=[.98, .945, 1.04][n],
                joint_demos=[6, 7, 6][n], exploration=[.11, .153, .098][n],
                options=OPTIONS, map_seeds=TRAIN)


def train(n):
    # Same data collection and optimizers as lab9.train. Change the frozen
    # network configurations, teacher mix and demonstration random streams.
    import train6
    from core import kitchen, Controller
    from cross import predict
    from dynamics import initial, encode, decode, step
    from neural_partner import feature, fit
    begin = time.perf_counter()
    cfg = config(n)
    name, seed = cfg['teacher'], cfg['seed']
    maps = training_maps()
    samples = len(maps) * 10 * 800
    X = np.zeros((samples, 151 if n == 2 else 118), 'f')
    M = np.zeros((samples, 22), 'i1')
    y = np.zeros(samples, 'i')
    j = 0
    rec = []
    for idx, m in enumerate(maps):
        for e in range(10):
            s = seed + idx * 500 + e
            rng = np.random.default_rng(s)
            o = initial(m, s)
            if e % 2:
                o['players'].reverse()
            k = kitchen(o)
            z = encode(k, o)
            ctrl = Controller(OPTIONS[e], True, n != 2 or e % 5 != 0, s)
            target = e < cfg['joint_demos']
            orders = 0
            for t in range(400):
                pref = ctrl.pair(decode(k, z, t))
                alt = [predict(k, z, i, (e + 1) % 3) for i in (0, 1)]
                label = pref if target else alt
                acts = label.copy()
                for i in (0, 1):
                    if n == 2:
                        X[j] = feature(k, z, i, t)
                    else:
                        X[j], M[j] = train6.encode_menu(k, z, i, t, cfg['nav'])
                    y[j] = label[i]
                    j += 1
                    if e % 4 == i:
                        acts[i] = (alt if target else pref)[i]
                    if rng.random() < cfg['exploration']:
                        acts[i] = int(rng.integers(6))
                z, r = step(k, z, *acts)
                orders += r
            rec.append((m['id'], s, orders))
    assert j == samples == 160000
    if n == 2:
        w, trace = fit(X, y, seed, cfg['epochs'])
    else:
        w, trace = train6.train(X, M, y, cfg)
    assert all(np.isfinite(a).all() for a in w)
    assert [a.shape[1] for a in w[::2]] == cfg['width'] + [6 if n == 2 else 22]
    path = D / (name + '.npz')
    np.savez(path, **{f'w{i}': a for i, a in enumerate(w)})
    save(D / (name + '.json'), dict(name=name, config=cfg, weights=sha(path), samples=samples,
         trace=trace, episodes=rec, seconds=time.perf_counter()-begin,
         dataset=hashlib.sha256(X.tobytes() + M.tobytes() + y.tobytes()).hexdigest()))
    return name, sha(path)


if __name__ == '__main__':
    assert __debug__
    maps = layouts()
    assert len({tuple(m['grid']) for m in training_maps() + maps[10:]}) == 30
    base = freeze(R / 'base')
    with ProcessPoolExecutor(1) as pool:
        partners = dict(pool.map(train, range(3)))
    for name, digest in partners.items():
        assert digest == sha(D / (name + '.npz'))
        assert peer(name) is not None
    save(D / 'holdout-design.json', dict(training=sha(Path(__file__)), maps=maps,
         partners=partners, base=base, origins=TRAIN, evaluation=TEST,
         metadata={n: sha(D / (n + '.json')) for n in NAMES},
         public_peers=NAMES, new_peers=NAMES[1:], evaluation_seed=1917548))
    print(partners, flush=True)




