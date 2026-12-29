"""Action likelihood under a mixture of our movement clones. Current interaction only."""
import numpy as np
from functools import lru_cache
from dynamics import step
NEUTRAL = [0.0] * 9


def feature(k, z, i, t):
    """First steps to several independent candidate tasks; no teacher action."""
    s, r, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    loose = dict(items)
    dist = k.dist
    here = s in k.feed
    f = [i, float(here), bool(k.bridge), k.ring, t > 365]
    for held in (h, g):
        f.extend([held == x for x in (1, 3, 5, 9)])
    for p in (pots + (24,))[:2]:
        f.extend((p == 0, p == 21, p == 22, p == 23, p <= 20, min(20, p) / 20))
    f.extend(
        (
            sum(hh == 3 for c, hh in items) / 3,
            any(hh == 5 for c, hh in items),
            any(hh == 9 for c, hh in items),
            len(items) / 4,
            max(pots) > 20,
            min(pots) <= 20,
        )
    )
    f.extend(n // 4 == r // 4 for n in k.moves[s][:4])
    f.extend(n // 4 != s // 4 for n in k.moves[s][:4])
    f.extend(s % 4 == d for d in range(4))

    def add(candidates, wait=0):
        if not candidates:
            f.extend(NEUTRAL)
            return
        _, c = min(candidates)
        a = k.first[c][s]
        f.extend((1, dist[c][s] / 12, wait / 20))
        f.extend(a == d for d in range(6))

    def closest(cs):
        add([(dist[c][s], c) for c in cs if s in dist[c]])

    closest(k.onions)
    closest(k.plates)
    closest(k.goals)
    for typ in (3, 5, 9):
        closest(c for c, v in items if v == typ)
    closest(c for c in k.counters if c not in loose)
    add(
        [
            (dist[c][s] + 0.9 * k.relay[c], c)
            for c in k.bridge
            if c not in loose and s in dist[c]
        ]
    )
    fill = [(p, m) for p, m in zip(k.pots, pots) if m > 20 and s in dist[p]]
    cook = [(p, m) for p, m in zip(k.pots, pots) if m <= 20 and s in dist[p]]
    closest(p for p, _ in fill)
    add([(dist[p][s] + (m - 21) * 5, p) for p, m in fill])
    add([(max(dist[p][s], m + 1) + 0.12 * m, p) for p, m in cook], min(pots))
    add([(dist[p][s], p) for p, m in cook], min(pots))
    return f


def softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def forward(xs, weights):
    A, a, B, b, C, c = weights
    h = np.maximum(xs @ A + a, 0)
    g = np.maximum(h @ B + b, 0)
    return h, g, g @ C + c



@lru_cache(2)
def get(path):
    with np.load(path,allow_pickle=False)as f:
        return tuple(tuple(f[q+str(j)] for q in 'AaBbCc') for j in range(3))
def transitions(k,x,z,i,last):
    j=1-i
    if x[j+2]!=z[j+2]:return (5,)
    if x[j]!=z[j]:return (z[j]%4,)
    return tuple(b for b in range(6)if step(k,x,*((b,last)if i else(last,b)))[0]==z)
def assess(x,legal,weights):
    p=sum(softmax(forward(x,par)[2]*.90)for par in weights)/len(weights)
    p=p*.947+(.053/6.)
    mass=(p*legal).sum(axis=-1)
    return np.stack((np.log(np.maximum(mass,.001)),mass,mass>.60,mass<.12,mass<.025,
                     np.maximum(0.,-np.log(np.maximum(mass,.001))+(p*np.log(p)).sum(axis=-1)),p.max(axis=-1)),axis=-1)
class Tone:
    def __init__(self):
        self.n=0;self.stat=np.zeros(7,'f')
    def note(self,k,z,i,t,w,params):
        if not t or t>112:return
        legal=np.zeros(6,'f')
        for b in transitions(k,w.before,z,i,w.last):legal[b]=1
        x=np.array(feature(k,w.before,1-i,t-1),'f')
        self.stat+=assess(x,legal,get(params));self.n+=1
    def average(self):
        return self.stat/max(1,self.n)

