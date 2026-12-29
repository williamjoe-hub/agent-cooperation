"""Free the target cook's likely way out and approach the station from the opposite side."""

from dynamics import encode
from work13 import area, enact
from robust import journeys
import aisle25, rapid25, carriage25, vacate25, unblock25

MODE = 0


class History(vacate25.History):
    def __init__(self):
        super().__init__()
        self.side = {}
        self.success = {}
        self.leaves = {}
        self.block = None
        self.trials = 0
        self.press = 0

    def next(self, k, x, y):
        if self.path:
            tile, a = self.path.pop()
            if tile == x and y == self.target:
                return a
            self.path.clear()

    def observe(self, k, z, i):
        old = self.z
        self.see(k, z, i)
        if old is None:
            return
        x, y = z[i] // 4, z[1 - i] // 4
        was, station = old[i] // 4, old[1 - i] // 4
        if station != y:
            self.leaves[station, y] = 1 + self.leaves.get((station, y), 0)
            if x == station:
                self.success[station, was] = 1 + self.success.get((station, was), 0)
            self.trials = 0
        aimed = k.moves[old[i]][self.a] // 4
        if aimed == station and aimed != x:
            self.side[station, was] = 1 + self.side.get((station, was), 0)
        if not self.other or not self.dry:
            self.trials = 0


def favor(k, s, q, v, ts, r):
    x, y = s // 4, q // 4
    slots = unblock25.exits(k, s, y)
    if not slots:
        return
    if v == 9:
        goal = k.goals
    elif v == 5:
        goal = tuple(p for p, t in zip(k.pots, ts) if t <= 20)
    elif v == 3:
        goal = tuple(p for p, t in zip(k.pots, ts) if t > 20)
    else:
        goal = k.onions if max(ts) > 20 and min(ts) > 8 else k.plates
    near = min((k.dist[p][q] for p in goal), default=0)
    candidate = []
    for c, route, b in slots:
        if len(route) > 12 and len(slots) < 3 and r.trials >= 2:
            continue
        prior = r.side.get((y, c), 0)
        leak = r.leaves.get((y, c), 0)
        hit = r.success.get((y, c), 0)
        looking = k.moves[q][q % 4] // 4 == c
        preferred = any(k.dist[p][4 * c] < near for p in goal)
        fee = (
            min(prior, 36)
            + 0.55 * len(route)
            + 9 * leak
            - 13 * hit
            + 6 * looking
            + 4 * preferred
        )
        if r.trials % 2 == 0 and c == x:
            fee += 14
        candidate.append((fee, len(route), c, route, b))
    if not candidate:
        return
    _, _, cell, path, b = min(candidate)
    return len(slots), cell, path, b


def attempt(k, z, i, r, left):
    if area(k) < 0 or left < 5:
        return
    r.observe(k, z, i)
    s, q, h, v, timers, it = z[i], z[1 - i], z[i + 2], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    if not r.limit:
        if r.cool:
            return
        n = (11, 21, 9, 15, 24, 7)[MODE]
        if r.still < n or r.dry < n + 2 or r.other < n or r.own < n // 2 or r.hits < 4:
            return
        job = vacate25.available(k, s, h, timers, it, y)
        if job and MODE == 3:
            return
        r.limit = (45, 57, 52, 36, 54, 35)[MODE]
        r.target = y
        r.rounds = 0
        r.chosen = None
    a = r.next(k, x, y)
    if a is not None:
        return a
    job = vacate25.available(k, s, h, timers, it, y)
    if job:
        r.commit(k, s, job)
        return r.next(k, x, y)
    offer = favor(k, s, q, v, timers, r)
    if not offer:
        r.limit = 0
        return
    options, c, walk, b = offer
    push = (13, 17, 11, 9, 22, 12)[MODE]
    count = r.trials
    r.trials += 1
    single = options == 1
    if single and MODE in (1, 2, 4) and count % 3 == 1 and r.rounds < 2 and left > 18:
        stage = vacate25.stage(k, s, h, timers, it, y, r.staged, r.chosen)
        if stage:
            route, r.chosen = stage
            r.rounds += 1
            r.commit(k, s, route)
            return r.next(k, x, y)
    if single and (count % 2 == 0 or MODE in (0, 2, 3, 5)):
        path = vacate25.pocket(k, s, y, r.tried, (2, 4, 3, 6)[count % 4])
        if path:
            walk = path + (4,) * 3 + tuple(a ^ 1 for a in reversed(path))
    r.commit(k, s, walk)
    if walk:
        end = s
        for a in walk:
            end = k.moves[end][a]
        if end // 4 != c:
            return r.next(k, x, y)
    # A blocked request keeps us in this cell. On success the next observation
    # invalidates this queue since the other cook has vacated the access tile.
    r.path = [(c, b)] * push + r.path
    if walk:
        return r.next(k, x, y)
    r.path.pop()
    return b


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e, "shift25"):
        e.shift25 = History()
    r = e.shift25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
