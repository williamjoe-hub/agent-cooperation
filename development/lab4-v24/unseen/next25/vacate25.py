"""When a persistent occupied station makes the next job impossible, clear exits or stage stock."""

from functools import lru_cache
from dynamics import encode
from work13 import area, enact
from robust import journeys
import rapid25, carriage25, aisle25

MODE = 0


@lru_cache(2048)
def floor(k, s, y):
    adj, steps, _ = aisle25.lanes(k)
    routes = {s: ()}
    cells = [s]
    for u in cells:
        if len(routes[u]) >= 10:
            continue
        for v in adj[u]:
            if v in routes or v == y:
                continue
            cells.append(v)
            routes[v] = routes[u] + (steps.index(v - u),)
    return routes


def pocket(k, s, y, tried, span):
    adj, steps, _ = aisle25.lanes(k)
    x = s // 4
    options = []
    for c, route in floor(k, x, y).items():
        distance = abs(c % k.w - y % k.w) + abs(c // k.w - y // k.w)
        if not route or distance < 2:
            continue
        fee = (
            1.3 * abs(distance - span)
            + 0.32 * len(route)
            - 0.24 * len(adj[c])
            + 2.5 * tried.get(c, 0)
        )
        options.append((fee, c, route))
    if options:
        _, c, route = min(options)
        tried[c] = tried.get(c, 0) + 1
        return route


def available(k, s, h, timers, it, y):
    paths = journeys(k, s, y)
    ready = {p: t for p, t in zip(k.pots, timers) if t <= 20 and p in paths}
    loads = {p: t for p, t in zip(k.pots, timers) if t > 20 and p in paths}
    goal = any(g in paths for g in k.goals)
    choices = []

    def pick(sites, priority, delay=None):
        for c in sites:
            for face, path in paths.get(c, ()):
                wait = max(0, delay[c] + 1 - len(path)) if delay else 0
                if wait:
                    path = path[:-1] + (4,) * wait + (5,)
                choices.append((len(path) + priority, path))

    if h == 9:
        pick(k.goals, 0)
    elif h == 3:
        for p, t in loads.items():
            pick((p,), 1.5 * (t - 21))
    elif h == 5:
        pick(ready, 0, ready)
    else:
        if goal:
            pick([c for c, w in it if w == 9], -40)
        if ready:
            pick(
                k.plates + tuple(c for c, w in it if w == 5),
                min(ready.values()) * 0.32 - 3,
            )
        if loads:
            pick(k.onions + tuple(c for c, w in it if w == 3), 0)
    return min(choices)[1] if choices else None


def stage(k, s, h, timers, it, y, used, hold):
    if h == 1:
        # Carry a spare bowl or ingredient toward the first stove.
        targets = k.onions if min(timers) <= 20 else k.plates
        if hold and hold == targets:
            return
    else:
        taken = dict(it)
        targets = tuple(c for c in k.counters if c not in taken)
    choices = []
    paths = journeys(k, s, y)
    for c in targets:
        for f, route in paths.get(c, ()):
            if len(route) > 18:
                continue
            x = f // 4
            near = abs(x % k.w - y % k.w) + abs(x // k.w - y // k.w)
            if h == 1:
                fee = len(route)
            else:
                next_work = k.goals if h == 9 else k.pots
                fee = (
                    len(route)
                    + 0.26 * min(k.dist[p][f] for p in next_work)
                    + 2 * (near <= 1)
                )
            fee += 2.5 * used.get(c, 0)
            choices.append((fee, route, c))
    if choices:
        _, route, c = min(choices)
        used[c] = used.get(c, 0) + 1
        return route, targets


class History:
    def __init__(self):
        self.a = 4
        self.z = None
        self.own = self.other = self.still = self.hits = self.dry = 0
        self.n = self.moves = self.attempts = self.rounds = 0
        self.target = None
        self.chosen = None
        self.limit = self.cool = 0
        self.path = []
        self.tried = {}
        self.staged = {}
        self.busy = 0
        self.last = 0

    def see(self, k, z, i):
        old = self.z
        self.z = z
        if old is None:
            return
        x, y = z[i] // 4, z[1 - i] // 4
        self.n += 1
        self.cool = max(0, self.cool - 1)
        self.own = self.own + 1 if old[2 + i] == z[2 + i] else 0
        self.other = self.other + 1 if old[3 - i] == z[3 - i] else 0
        self.still = self.still + 1 if old[1 - i] // 4 == y else 0
        progress = any(
            t > 20 and u < t or u > 20 and t <= 20 for t, u in zip(old[4], z[4])
        )
        progress |= 9 in old[2:4] and 9 not in z[2:4] and old[5] == z[5]
        self.dry = 0 if progress else self.dry + 1
        if not self.still or not self.own or not self.other or progress:
            self.hits = 0
        self.hits += int(k.moves[old[i]][self.a] // 4 != x)
        if self.limit:
            self.limit -= 1
            if progress or not self.other or y != self.target or not self.limit:
                self.path.clear()
                self.limit = 0
                self.cool = 6
        if not self.other or progress:
            self.attempts = 0
            self.tried.clear()
            self.staged.clear()

    def commit(self, k, s, route):
        self.path = []
        for a in route:
            self.path.append((s // 4, a))
            s = k.moves[s][a]
        self.path.reverse()

    def next(self, k, x, y):
        if self.path:
            tile, a = self.path.pop()
            if tile == x and k.moves[4 * x][a] // 4 != y:
                return a
            self.path.clear()


def attempt(k, z, i, r, left):
    if area(k) < 0 or left < 5:
        return
    r.see(k, z, i)
    s, q, h, v, timers, it = z[i], z[1 - i], z[i + 2], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    if not r.limit:
        if r.cool:
            return
        n = (14, 12, 12, 21, 10, 19, 9, 23)[MODE]
        if r.still < n or r.dry < n + 2 or r.other < n or r.own < n // 2 or r.hits < 4:
            return
        if left < 11:
            return
        r.limit = (31, 38, 45, 54, 34, 34, 34, 43)[MODE]
        r.target = y
        r.attempts += 1
        r.rounds = r.moves = 0
        r.chosen = None
        r.busy = 0
    a = r.next(k, x, y)
    if a is not None:
        return a
    direct = available(k, s, h, timers, it, y)
    if direct and not r.busy:
        r.commit(k, s, direct)
        return r.next(k, x, y)
    may_stage = MODE in (1, 2, 3, 6, 7) or MODE == 4 and r.attempts >= 2
    if MODE in (2, 3) and r.moves < 1:
        may_stage = False
    if MODE == 1 and h == 9:
        may_stage = False
    if MODE == 7 and v == 1:
        may_stage = False
    if may_stage and r.rounds < 2 and left >= 18:
        item = stage(k, s, h, timers, it, y, r.staged, r.chosen)
        if item is not None:
            route, r.chosen = item
            if len(route) + 3 < r.limit:
                r.rounds += 1
                r.moves += 1
                r.commit(k, s, route)
                return r.next(k, x, y)
    span = (2, 4, 3, 6)[(r.moves + r.attempts - 1) % 4]
    if MODE == 5:
        span = (5, 8, 4)[r.moves % 3]
    path = pocket(k, s, y, r.tried, span)
    if not path:
        r.limit = 0
        r.cool = 6
        return
    r.moves += 1
    r.commit(k, s, path + (4,) * (2 if MODE in (1, 3, 5, 6) else 4))
    return r.next(k, x, y)


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e, "vacate25"):
        e.vacate25 = History()
    r = e.vacate25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
