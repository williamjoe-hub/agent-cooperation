"""Supply from the left of the small divider after a successful handoff."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from rescue27 import send
from track25 import Track

TABLE = Path(__file__).parent / 'wharf30_swift.npz'
VARIANT = 'twin'

@lru_cache(1)
def load():
    with np.load(TABLE, allow_pickle=False) as d:
        weights = {int(c): 3 ** index for index, c in enumerate(d['boxes'])}
        return (d['si'].tolist(), d['qi'].tolist(), int(d['nv']), int(d['nt']),
                weights, d['layers'].tolist(), np.cumsum(d['keys'], dtype=np.uint32), d['act'])


def answer(z, i, t):
    si, qi, nv, nt, weights, layers, keys, actions = load()
    a, b = si[z[i]], qi[z[1-i]]
    if a < 0 or b < 0:
        return
    row = (a * nv + b) * 16 + min(3, z[i+2] >> 1) * 4 + min(3, z[3-i] >> 1)
    stock = 0
    for c, h in z[5]:
        if c not in weights:
            continue
        if h not in (3, 5):
            return
        stock += weights[c] * (h >> 1)
    p, q = z[4]
    code = (stock * 23 + q - (q > 20)) * 23 + p - (p > 20)
    key = layers[400-t] + row * nt + code
    index = keys.searchsorted(np.uint32(key))
    if index < len(keys) and int(keys[index]) == key:
        return int(actions[index])


def act(e, o, old):
    a = old(e, o)
    if e.surface24 != 2 or getattr(e, 'wharf_done', False):
        return a
    t, i = o['step'], e.role
    if not hasattr(e, 'wharf_track'):
        if o['players'][i]['position'][0] >= e.k.w // 2:
            e.wharf_done = True
            return a
        e.wharf_track = Track()
    from dynamics import encode
    w = e.wharf_track
    z = encode(e.k, o)
    w.observe(e.k, z, i, t)
    w.last = int(a)
    if e.active or t < 29:
        return a
    drops = sum(w.stats[1][5:8])
    if not hasattr(e, 'wharf_started'):
        if t > 68 or drops:
            e.wharf_done = True
            return a
        if w.fed < 6 or w.moved < .11*t or w.strong() or not w.other() or min(w.bad) < .12*t:
            return a
        if not w.sold and max(z[4]) > 20:
            return a
        e.wharf_started = t
    if w.dry >= 29 or t - w.since[1][4] >= 62 or drops >= 4:
        e.wharf_done = True
        return a
    if w.pause >= 5 or w.still >= 17 or w.nochange >= 21 or w.dry >= 24:
        return a
    b = answer(z, i, t)
    if b is None:
        e.wharf_miss = getattr(e,'wharf_miss',0) + 1
        return a
    if b == a:
        return a
    e.wharf_hits = getattr(e,'wharf_hits',0) + 1
    b = send(e, b)
    if hasattr(e, 'crossing27'):
        e.crossing27.w.last = b
        e.crossing27.a.pick = -1
    if hasattr(e, 'pantry27'):
        e.pantry27.last = b
    if hasattr(e, 'm25'):
        e.m25.last = b
        e.m25.option = -1
    return w.sent(e, b, 36)


# Local benchmark adapter only.
def install(sub, args):
    global TABLE, VARIANT
    from hashlib import sha256
    from setup30 import P
    TABLE = P / 'wharf30_swift.npz'
    assert sha256(TABLE.read_bytes()).hexdigest() == '28e7210e128ff409fc0667d4da927d73ec77b25df023ad2743ed2367a893a9e5'
    VARIANT, = args
    assert VARIANT in ('twin',)
    old = sub.Episode.act
    def patch(e, o):
        a = act(e, o, old)
        if o['step'] == 399 and hasattr(e, 'wharf_started'):
            e.debug26 = {'eligible': 1, 'start': e.wharf_started, 'hits': getattr(e, 'wharf_hits', 0), 'miss': getattr(e, 'wharf_miss', 0), 'done': int(bool(getattr(e, 'wharf_done', False)))}
        return a
    sub.Episode.act = patch


