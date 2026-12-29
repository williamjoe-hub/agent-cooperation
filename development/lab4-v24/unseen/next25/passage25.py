"""Estimate whether the peer's likely target really lies beyond a contested cut vertex."""

from functools import lru_cache
from dynamics import encode
from robust import journeys
from work13 import area, enact
import aisle25, through25, rapid25, carriage25, pantry25

MODE = 0


class History(through25.History):
    def __init__(self):
        super().__init__()
        self.face = 0
        self.evidence = []

    def observe(self, k, z, i):
        old = self.z
        self.see(k, z, i)
        if not old:
            return
        y = z[1 - i] // 4
        x = z[i] // 4
        arrived = k.moves[z[1 - i]][z[1 - i] % 4] // 4
        if arrived == x:
            self.face += 1
        if self.ours == 0 or self.theirs == 0:
            self.face = 0


def jobs(k, h, v, ts, it, s):
    if h == 9:
        return k.goals
    if h == 3:
        return tuple(p for p, t in zip(k.pots, ts) if t > 20)
    if h == 5:
        return tuple(p for p, t in zip(k.pots, ts) if t <= 20)
    loose = tuple(c for c, w in it if w == 9)
    if loose:
        return loose
    plate = k.plates + tuple(c for c, w in it if w == 5)
    veg = k.onions + tuple(c for c, w in it if w == 3)
    if min(ts) <= 20 and (v != 5 or max(ts) <= 20) and (min(ts) <= 12 or max(ts) <= 20):
        return plate
    return veg


def blocked(k, s, x, targets):
    if not targets:
        return 0
    nearest = min(k.dist[c][s] for c in targets)
    paths = journeys(k, s, x)
    clear = min((len(m) for c in targets for _, m in paths.get(c, ())), default=100)
    return clear - nearest


def guide(k, x, y, goals, ours, hold):
    adj, narrow, steps = through25.geometry(k)
    options = []
    for path, degree, count in through25.exits(k, x, y):
        cell = path[-1]
        gate = path[-2]
        face = 4 * gate + steps.index(gate - path[-3]) if len(path) >= 3 else 4 * gate
        near = journeys(k, face, cell)
        penalty = min((len(m) for c in goals for _, m in near.get(c, ())), default=70)
        clean = min((k.dist[c][face] for c in goals), default=70)
        debt = penalty - clean
        us = min((k.dist[c][4 * cell] for c in ours), default=0)
        route = tuple(steps.index(v - u) for u, v in zip(path, path[1:]))
        fee = 1.1 * len(path) + debt + 0.17 * us - 0.27 * degree
        options.append((fee, len(path), route))
    if options:
        _, _, route = min(options)
        return route + (4,) * hold


def attempt(k, z, i, r, left):
    if area(k) not in (2, 3) or pantry25.zone(k) or left < 5:
        return
    r.observe(k, z, i)
    s, q, h, v, ts, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    a = r.next(k, x, y)
    if a is not None:
        return a
    if r.wait or r.fail < 3 or r.repeat < 2 or r.tried >= 2:
        return
    adj, narrow, steps = through25.geometry(k)
    if x not in narrow and y not in narrow:
        return
    if y not in adj[x] and not any(y in adj[u] for u in adj[x]):
        return
    if min(r.ours, r.theirs) < (14, 17, 12, 22, 20, 16, 14, 18)[MODE]:
        return
    if r.repeat < 3 and len(set(r.ticks)) >= 6:
        return
    us = jobs(k, h, v, ts, it, s)
    peer = jobs(k, v, h, ts, it, q)
    debt = blocked(k, q, x, peer)
    mine = blocked(k, s, y, us)
    if MODE in (0, 1, 3, 6) and debt < 4:
        return
    if MODE in (2, 4) and debt < 3 and mine < 3:
        return
    if MODE in (5, 7) and r.face < 2 and debt < 5:
        return
    if MODE == 6 and mine < 3:
        return
    if MODE in (0, 2, 3, 4, 5, 7) and mine < 4:
        alt = aisle25.detour(k, s, h, v, ts, it, y, r.theirs)
        if alt and len(alt) > 1 and alt[-1] == 5:
            r.commit(k, s, alt)
            return r.next(k, x, y)
    if MODE in (2, 3, 4, 7):
        p = guide(k, x, y, peer, us, 3)
    else:
        p = through25.retreat(k, x, y, ts, it, h, v, r.theirs, 4)
    if not p:
        return
    r.commit(k, s, p)
    return r.next(k, x, y)


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e, "passage25"):
        e.passage25 = History()
    r = e.passage25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
