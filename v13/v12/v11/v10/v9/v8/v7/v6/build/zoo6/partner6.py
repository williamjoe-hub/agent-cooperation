"""A separate local test pool. No V6 policy imports or runs these networks.

Actor probabilities are mixtures of (possibly overlapping) visible navigation
primitives. The logits are learned from observed teacher actions. Invalid targets
are masked. The network sees no teacher action and does not call any teacher.
"""
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.append(str(ROOT / 'src'))
import numpy as np
from core import kitchen
from dynamics import encode
from cross import routes
from neural_partner import forward, softmax

CONFIG = {
    "rush": dict(split="development", seed=602341, teacher="delivery",
                 nav="distance", temperature=0.86, noise=0.042, exploration=0.120,
                 episodes=17, epochs=16, width=[64,40]),
    "team": dict(split="development", seed=704219, teacher="option",
                 nav="pose", temperature=0.96, noise=0.048, exploration=0.098,
                 episodes=21, epochs=18, width=[92,60]),
    "hold": dict(split="test", seed=841047, teacher="patient+option",
                 nav="distance", temperature=0.91, noise=0.033, exploration=0.145,
                 episodes=20, epochs=16, width=[84,48]),
}


def encode_menu(k, z, i, t, nav):
    """Describe work options using only the currently observed state."""
    s, q, h, mate, pots, items = z[i], z[1-i], z[2+i], z[3-i], z[4], z[5]
    occupied = dict(items)
    count = lambda typ: sum(v == typ for _,v in items)
    reach = routes(k,s) if nav == "distance" else None
    d = k.dist
    free = [c for c in k.bridge if c not in occupied]
    f = [i, s in k.feed, bool(k.bridge), k.ring, t > 365]
    for hand in (h, mate):
        f.extend(hand == n for n in (1,3,5,9))
    for p in (pots+(24,))[:2]:
        f.extend([p == n for n in (0,21,22,23)])
        f.extend((p <= 20, min(20,p) / 20))
    req = sum(max(0,p-20) for p in pots)
    f.extend([count(3)/3, count(3)>=2, count(5)>0, count(9)>0, len(items)/5,
              bool(req), min(pots)<=20, len(free)/4, len(free)>1, bool(free),
              (count(3)+(mate==3)) >= req, sum(p<=20 for p in pots)/2,
              mate==1 and q not in k.feed, req/6, min(pots)/23])
    f.extend(x//4 == q//4 for x in k.moves[s][:4])
    f.extend(x//4 != s//4 for x in k.moves[s][:4])
    # The first six slots let the model express waiting, exploration and detours.
    actions = [0,1,2,3,4,5]
    def add(sites, bonus=None):
        best, a, dist = None, -1, 0.0
        for c in sites:
            if s not in d[c]:
                continue
            if reach is not None:
                ds, action = reach[c]
                ds *= .1
            else:
                ds, action = d[c][s], k.first[c][s]
            key = (ds + (bonus[c] if bonus else 0.0), c)
            if best is None or key < best:
                best, a, dist = key, action, ds
        actions.append(a)
        f.extend((a>=0, dist/12, a==5, 0<=a<4 and k.moves[s][a]//4==q//4))
    add(k.onions)
    add(k.plates)
    add(k.goals)
    for v in (3,5,9):
        add(c for c,item in items if v==item)
    add(c for c in k.counters if c not in occupied)
    add(free)
    add(free,k.relay)
    available = {c:t for c,t in zip(k.pots,pots) if t>20}
    cooking = {c:t for c,t in zip(k.pots,pots) if t<=20}
    add(available)
    add(available,{c:5*(v-21) for c,v in available.items()})
    add(available,{c:7*(v-21)+1.5*k.pot_cost[c] for c,v in available.items()})
    add(cooking)
    add(cooking,{c:.2*v for c,v in cooking.items()})
    add(cooking,{c:.1*v for c,v in cooking.items()})
    add(cooking,{c:max(0,v+1-d[c].get(s,99))+.1*v for c,v in cooking.items()})
    for pose in (s,q):
        trip = min((d[b][pose]+k.link[b,p] for b in k.plates+tuple(c for c,v in items if v==5)
                    if pose in d[b] for p in cooking), default=99)
        f.extend((min(20,trip)/20, trip<=min(pots), trip+5<=min(pots)))
    return f, actions


def distribution(logits, menu, temp=1.0):
    # Encourage grounded primitives over a bare direction when both are possible.
    logits[:,[0,1,2,3,5]] -= 2.7
    logits[menu < 0] = -1.e6
    return softmax(logits / temp)


class Partner:
    def __init__(self, name):
        self.name = name
        self.cfg = CONFIG[name]
        with np.load(HERE / (name+".npz"), allow_pickle=False) as v:
            self.w = [v[f"w{i}"] for i in range(6)]

    def reset(self, seeds, role):
        self.role = role
        self.rng = [np.random.default_rng(int(s)) for s in seeds]
        self.ks = [None]*len(seeds)

    def act_batch(self, observations):
        assert len(observations)==len(self.ks)
        rows = []
        for i,ob in enumerate(observations):
            if self.ks[i] is None:
                self.ks[i] = kitchen(ob)
            k = self.ks[i]
            rows.append(encode_menu(k,encode(k,ob),self.role,ob["step"],self.cfg['nav']))
        x, menu = map(np.asarray, zip(*rows))
        logits = forward(x.astype("f"),self.w)[-1]
        prob = distribution(logits,menu,self.cfg["temperature"])
        result = []
        for tasks,p,rng in zip(menu,prob,self.rng):
            if rng.random() < self.cfg["noise"]:
                action = int(rng.integers(5))
            else:
                # Roundoff at one must not select an unavailable item.
                lo = np.cumsum(p, dtype=float)
                idx = int(np.searchsorted(lo, rng.random()*lo[-1],side="right"))
                action = int(tasks[idx])
            assert 0 <= action < 6
            result.append(action)
        return result
