"""Independent V23 test panel, following lab9.train with independent demonstrations."""
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
R=D.parent
P22=R/'v22' if (R/'v22').exists() else R.parent/'lab4-v22'
P21=P22/'v21' if (P22/'v21').exists() else R.parent/'lab4-v21-r'
P20=P21/'v20' if (P21/'v20').exists() else R.parent/'lab4-v20-r'
P19=P20/'v19' if (P20/'v19').exists() else R.parent/'lab4-v19'
P18=P19/'v18' if (P19/'v18').exists() else R.parent/'lab4-v18'
P17=P18/'v17' if (P18/'v17').exists() else R.parent/'lab4-v17'
P16=P17/'v16' if (P17/'v16').exists() else R.parent/'lab4-v16'
P15=P16/"v15" if (P16/"v15").exists() else R.parent/"lab4-v15-r"
P14=P15/'v14' if (P15/'v14').exists() else R.parent/'lab4-v14'
P13=P14/'v13' if (P14/'v13').exists() else R.parent/'lab4-v13'
P12=P13/'v12' if (P13/'v12').exists() else R.parent/'lab4-v12'
P11=P12/'v11' if (P12/'v11').exists() else R.parent/'lab4-v11'
P10=P11/'v10' if (P11/'v10').exists() else R.parent/'lab4-v10'
Q=P10/'v9' if (P10/'v9').exists() else R.parent/'lab4-v9'
sys.path.insert(0,str(Q/'build'))
from lab9 import *

D=Path(__file__).resolve().parent
R=D.parent
for arg in (str(R/'src'),str(D)):sys.path.insert(0,arg)
def public():return [dict(m,split='public') for m in read(R/'public-maps.json')]
def panel(name):
    if name in ('delta','kiwi','bronze'):
        sys.path.insert(0,str(P22/'build'))
        from lab22 import peer as old22
        return old22(name)
    if name in ('fjord','apricot','jasper'):
        sys.path.insert(0,str(P21/'build'))
        from lab21 import peer as cohort
        return cohort(name)
    if name in ('lagoon','lime','quartz'):
        sys.path.insert(0,str(P20/'build'))
        from lab20 import peer as prev20
        return prev20(name)
    if name in ('tide','mint','glow'):
        sys.path.insert(0,str(P19/'build'))
        from lab19 import peer as prev19
        return prev19(name)
    if name in ('olive','clay','flint'):
        sys.path.insert(0,str(P18/'build'))
        from lab18 import peer as prev18
        return prev18(name)
    if name in ('luna','coral','pine'):
        sys.path.insert(0,str(P17/'build'))
        from lab17 import peer as prev17
        return prev17(name)
    if name in ('mango','rose','azure'):
        sys.path.insert(0,str(P16/'build'))
        from lab16 import peer as prev16
        return prev16(name)
    if name in ('peach','lilac','indigo'):
        sys.path.insert(0,str(P15/'build'))
        from lab15 import peer as prev15
        return prev15(name)
    if name in ('steel','sienna','sky'):
        sys.path.insert(0,str(P14/'build'))
        from lab14 import peer as prev14
        return prev14(name)
    if name in ('pilot','moss','sous'):
        sys.path.insert(0,str(P13/'build'))
        from lab13 import peer as last
        return last(name)
    if name in ('scout','runner','clerk'):
        sys.path.insert(0,str(P12/'build'))
        from lab12 import peer as prev
        return prev(name)
    if name in ('cedar','birch','oak'):
        sys.path.insert(0,str(P11/'build'))
        from lab11 import peer as v11p
        return v11p(name)
    if name in ('cargo','coop','drift'):
        from lab9 import peer as previous
        return previous(name)
    if name in ('porter','spark','weave'):
        sys.path.insert(0,str(Q/'build/extra9'))
        from labextra import peer as latest
        return latest(name)
    if name in ('balanced','delivery','patient'):
        from policy_lib import greedy
        class Greedy:
            def reset(self,seeds,i):
                self.rng=[np.random.default_rng(s) for s in seeds];self.i=i
            def act_batch(self,obs):return [greedy(o,self.i,r,name) for o,r in zip(obs,self.rng)]
        return Greedy()
    return devpeer(name)
NAMES = ('amber', 'opal', 'slate')
TRAIN = (7306501, 7306502)
TEST = (7353067, 7353068)
OPTIONS = (3, 2, 4, 1, 0, 5, 2, 1, 5, 0)


def layouts():
    return public() + [dict(generate(f, s), split='new') for f in FAMILIES for s in TEST]


def training_maps():
    return public() + [generate(f, s) for s in TRAIN for f in FAMILIES]


def peer(name):
    if name not in NAMES:
        return panel(name)
    if name != 'slate':
        return frozen(name, D)
    from neural_partner import Neural
    p = D / 'slate.npz'
    meta = read(D / 'slate.json')
    assert sha(p) == meta['weights']
    cfg = meta['config']
    return Neural(p, cfg['temperature'], cfg['noise'])


def config(n):
    return dict(teacher=NAMES[n], seed=48714423 + n * 21233,
                width=[[80, 56], [88, 64], [80, 48]][n],
                epochs=[21, 22, 24][n], nav=['distance', 'pose', 'direct'][n],
                noise=[.049, .047, .042][n], temperature=[.925, .99, .98][n],
                joint_demos=[5, 6, 7][n], exploration=[.083, .139, .127][n],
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
    with ProcessPoolExecutor(3) as pool:
        partners = dict(pool.map(train, range(3)))
    for name, digest in partners.items():
        assert digest == sha(D / (name + '.npz'))
        assert peer(name) is not None
    save(D / 'design.json', dict(training=sha(Path(__file__)), maps=maps,
         partners=partners, base=base, origins=TRAIN, evaluation=TEST,
         metadata={n: sha(D / (n + '.json')) for n in NAMES},
         public_peers=NAMES, new_peers=NAMES[1:], evaluation_seed=1380707))
    print(partners, flush=True)




