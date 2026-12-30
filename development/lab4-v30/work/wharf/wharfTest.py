"""Supply from the left of the small divider after a successful handoff."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from rescue27 import send
from track25 import Track
from option25 import paths
from dynamics import encode

TABLE = Path(__file__).parent / 'wharf30_swift.npz'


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


def supply(k, z, i, slot):
    # The receiver is waiting at a free counter. Put the surplus onion
    # aside and offer a plate at that counter before supplying more onions.
    routes = paths(k, z[i])
    occupied = dict(z[5])
    if slot in occupied or slot not in routes:
        return
    hand = z[2+i]
    if hand == 5:
        return routes[slot].first
    if hand == 3:
        targets = [c for c in k.counters if c not in k.bridge and c not in occupied]
    elif hand == 1:
        targets = k.plates
    else:
        return
    near = min(((routes[c].d, c) for c in targets if c in routes), default=None)
    if near is not None:
        return routes[near[1]].first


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
    w = e.wharf_track
    z = encode(e.k, o)
    w.observe(e.k, z, i, t)
    w.last = int(a)
    if e.active:
        return a
    if t <= 36 and max(z[4]) <= 20:
        e.wharf_dual = True
    if not getattr(e, 'wharf_dual', False):
        if t > 36:
            e.wharf_done = True
        return a

    drops = sum(w.stats[1][5:8])
    if not hasattr(e, 'wharf_started'):
        if drops:
            e.wharf_done = True
            return a
        if w.strong() or not w.other() or w.fed < 6:
            return a
        behind = t >= 80 and t >= 29*w.sold + 35
        idle = t >= 48 and w.dry >= 12 and min(z[4]) == 0
        if not w.sold:
            # Do not pass a seventh onion to an empty-handed cook
            # when both pots are full and the cook needs a plate.
            if not (max(z[4]) <= 20 and min(z[4]) == 0 and w.dry >= 6
                    and z[2+i] == 3 and z[3-i] == 1):
                return a
            slot = z[1-i] // 4 - 1
            if slot not in e.k.bridge or slot in dict(z[5]):
                return a
            e.wharf_rescue = slot
        elif not (behind or idle):
            return a
        e.wharf_started = t

    if w.dry >= 28 or t - w.since[1][4] >= 62 or drops >= 3:
        e.wharf_done = True
        return a
    b = None
    if (hasattr(e, 'wharf_rescue') and t < e.wharf_started + 11
            and not w.sold and z[3-i] == 1 and max(z[4]) <= 20):
        b = supply(e.k, z, i, e.wharf_rescue)
    if b is None:
        if not w.sold or w.pause >= 5 or w.dry >= 22 or w.still >= 18:
            return a
        b = answer(z, i, t)
        if b is None:
            return a
    if b == a:
        return a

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
    global TABLE
    from hashlib import sha256
    from setup30 import P
    TABLE = P / 'wharf30_swift.npz'
    assert sha256(TABLE.read_bytes()).hexdigest() == '28e7210e128ff409fc0667d4da927d73ec77b25df023ad2743ed2367a893a9e5'
    variant, = args
    assert variant in ('relief',)
    old = sub.Episode.act
    def patch(e, o):
        a = act(e, o, old)
        if o['step'] == 399 and hasattr(e, 'wharf_started'):
            e.debug26 = {'eligible': 1, 'start': e.wharf_started, 'rescue': int(hasattr(e,'wharf_rescue')), 'done': int(bool(getattr(e, 'wharf_done', False)))}
        return a
    sub.Episode.act = patch



