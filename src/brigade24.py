"""Contingency plan for the public multiroom board.

When one cook has not started loading a stove, solve a sequence of future
deliveries using all four shelf slots, hand capacity and both pot timers.
The unobstructed cost-to-go cache is a pure function of visible board state.
Traffic estimates and the current destination exist only within the episode.
"""

from functools import lru_cache
from robust import journeys
from lane24 import walk_to


# Facing tile and the two neighbors a cook can exit through.
SERVICE = {9: (10, 19, 11), 61: (52, 43, 51), 17: (16, 25, 15)}
WALL = (12, 21, 30, 39)
BITS = {c: 1 << i for i, c in enumerate(WALL)}


@lru_cache(2048)
def jobs(k, s, h, blocked=-1):
    """Use each slot in one direction to stop repeated drop/pick cycles."""
    paths = journeys(k, s, blocked)
    if h == 1:
        goals = (9, 61) + WALL
    elif h == 3:
        goals = (32, 6) + (WALL if s // 4 % 9 <= 2 else ())
    elif h == 5:
        goals = (32, 6)
    else:
        goals = (17,)
    return tuple(
        (c, end, path)
        for c in goals
        for end, path in paths.get(c, ())
        if c not in BITS or end // 4 == c + (1 if h == 1 else -1)
    )


def events(k, s, h, p, q, w, blocked=-1):
    """Enumerate legal interaction boundaries with exact cooking and waiting."""
    for c, end, path in jobs(k, s, h, blocked):
        dt = len(path)
        inv = 1
        stock = w
        if h == 1:
            if c == 61:
                if min(p, q) > 20:
                    continue
                inv = 5
            else:
                if max(p, q) <= 20:
                    continue
                if c != 9:
                    bit = BITS[c]
                    if not w & bit:
                        continue
                    stock ^= bit
                inv = 3
        elif h == 3:
            if c == 32:
                if q <= 20:
                    continue
            elif c == 6:
                if p <= 20:
                    continue
            else:
                bit = BITS[c]
                if w & bit:
                    continue
                stock |= bit
        elif h == 5:
            ready = p if c == 6 else q
            if ready > 20:
                continue
            dt = max(ready + 1, dt)
            inv = 9
        u = p if p > 20 else max(p - dt, 0)
        v = q if q > 20 else max(q - dt, 0)
        if c == 6:
            u = 23 if h == 5 else 19 if p == 21 else p - 1
        if c == 32:
            v = 23 if h == 5 else 19 if q == 21 else q - 1
        yield dt, (end, inv, u, v, stock), c, path


@lru_cache(64000)
def finish(k, s, h, p, q, w, n):
    """Minimum time for n deliveries on the restricted event graph."""
    if n <= 0:
        return 0
    best = 999
    for dt, z, c, path in events(k, s, h, p, q, w):
        eta = dt + finish(k, *z, n - (c == 17))
        if eta < best:
            best = eta
    return best


def face(s):
    return s // 4 + (-9, 9, 1, -1)[s % 4]


class Run:
    def __init__(self):
        self.exit = {}
        self.still = 0
        self.clash = 0
        self.hand = 0
        self.attempts = {}
        self.side = None
        self.probe = None
        self.old = None
        self.plan = None
        self.sample = 0

    def watch(self, k, z, i, last):
        s, b, h, g = z[i], z[1 - i], z[i + 2], z[3 - i]
        pos = s // 4
        q = b // 4
        old = self.old
        self.old = z
        if old is None:
            return
        j = 1 - i
        a = old[i]
        o = old[j]
        self.hand = self.hand + 1 if old[2 + i] == h else 0
        self.still = self.still + 1 if o // 4 == q else 0
        self.clash = self.clash + 1 if k.moves[a][last] // 4 != pos else 0
        if self.probe:
            row = self.attempts.setdefault(self.probe, [0, 0])
            row[0] += int(self.probe[0] == pos)
            row[1] += 1
            self.probe = None
        expected = k.moves[o][b % 4] // 4
        if o // 4 != q or o != b and expected != q:
            pair = (o // 4, expected)
            self.exit[pair] = self.exit.get(pair, 0) + 1

    def service(self, k, z, i, target):
        s, b = z[i], z[1 - i]
        pos = s // 4
        q = b // 4
        if target not in SERVICE:
            return
        tile, v, w = SERVICE[target]
        if q != tile or pos == tile:
            return
        self.sample += 1
        if tile == 10:
            if self.side not in (v, w) or self.clash >= 7:

                def score(x):
                    success, total = self.attempts.get((tile, x), (0, 0))
                    return (success + 1) / (total + 6)

                self.side = max((v, w), key=score)
                if self.clash >= 7 and pos in (v, w):
                    self.side = w + v - pos
            if pos == self.side:
                self.probe = (tile, pos)
                return (-9, 9, 1, -1).index(tile - pos)
            return walk_to(k, s, self.side, q)
        cost = self.exit.get((tile, v), 0) - self.exit.get((tile, w), 0)
        if cost == 0:
            cost = 1 if target == 61 else -1
        side = w if cost > 0 else v
        if abs(cost) < 2 and self.sample % 28 >= 18:
            side = v + w - side
        if pos == side:
            return (-9, 9, 1, -1).index(tile - pos)
        return walk_to(k, s, side, q)

    def cycle(self, k, z, i, t):
        s, b, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
        pos = s // 4
        q = b // 4
        if any((v != 3 and c in WALL) or v == 9 for c, v in items):
            return
        if h == 5 and min(pots) > 20 or h == 3 and max(pots) <= 20:
            return
        stock = sum(BITS.get(c, 0) for c, v in items if v == 3)
        key = (
            h,
            g,
            pots[0] if pots[0] > 20 else 0,
            pots[1] if pots[1] > 20 else 0,
            items,
        )
        if self.plan and self.plan[0] == key:
            _, dest, end = self.plan
            if self.clash >= 4 or self.hand >= 23:
                self.plan = None
        else:
            self.plan = None
        if pos == 52 and h == 1 and min(pots) <= 20:
            return k.first[61][s]
        if pos == 16 and h == 9:
            return k.first[17][s]
        if pos == 10 and h == 1 and min(pots) > 20:
            return k.first[9][s]
        if self.clash == 1 and abs(q - pos) in (2, 8, 10, 18):
            return 4
        if (
            self.clash
            and abs(q - pos) in (1, 9)
            and face(b) == pos
            and q not in (52, 10, 16)
        ):
            target = (
                17
                if h == 9
                else (
                    6
                    if h == 5 and pots[1] > 20
                    else 32 if h != 1 else 9 if min(pots) > 20 else 61
                )
            )
            options = [
                (k.dist[target][x], a)
                for a, x in enumerate(k.moves[s][:4])
                if x // 4 not in (q, pos)
            ]
            if options and self.clash >= 2:
                return min(options)[1]
        if self.hand >= 21 and h != 5:
            if h == 1 and q == 10 and min(pots) > 20:
                if stock.bit_count() < pots[1] - 20 or self.still < 4:
                    return self.service(k, z, i, 9)
                c = max(c for c, v in items if c in WALL and v == 3)
                for end1, path in journeys(k, s, q).get(c, ()):
                    if end1 // 4 == c + 1:
                        return path[0]
            if h == 9 and q == 16:
                return self.service(k, z, i, 17)
            if h == 1 and q == 52 and min(pots) <= 20 and (g == 5 or self.still < 18):
                return self.service(k, z, i, 61)
            if h == 1 and min(pots) <= 20 and pos % 9 >= 4:
                return k.first[61][s]
            return
        if self.plan is None:
            paths = list(events(k, s, h, *pots, stock))
            if self.clash >= 1 or self.still >= 3:
                options = list(events(k, s, h, *pots, stock, q))
                if options and (q != 52 or min(pots) > 20) and (q != 10 or h != 1):
                    paths += options
            if not paths:
                return
            n = min(6, max(1, t // 58 + 1))
            if q in (52, 43, 51) and g == 5 and t >= 100:
                n = min(4, n)

            def score(job):
                dt, zn, c, path = job
                w = dt + finish(k, *zn, n - int(c == 17))
                if zn[0] // 4 == q and c not in SERVICE:
                    w += 5 + min(28, self.still * 2 + self.clash * 4)
                if c not in SERVICE and k.moves[s][path[0]] // 4 == q and self.clash:
                    w += 8
                return w, dt, c

            while True:
                job = min(paths, key=score)
                if n == 1 or score(job)[0] <= t:
                    break
                n -= 1
            dt, zn, dest, path = job
            end = zn[0]
            self.plan = (key, dest, end)
        if dest in SERVICE:
            alt = self.service(k, z, i, dest)
            if alt is not None:
                return alt
        for block in (q, -1) if self.clash or self.still >= 2 else (-1,):
            for c, end1, path in jobs(k, s, h, block):
                if c == dest and end1 == end:
                    if h == 5 and len(path) == 1 and pots[int(c == 32)] > 0:
                        return 4
                    return path[0]


def action(e, obs, eligible):
    """Call every non-self step after sense24 updates the current observation."""
    if not hasattr(e, "brigade24"):
        e.brigade24 = Run()
    plan = e.brigade24
    sense = e.sense24
    plan.watch(e.k, sense.previous, e.role, sense.last)
    if eligible:
        u = plan.cycle(e.k, sense.previous, e.role, obs["remaining"])
        if u is not None:
            return u
    plan.plan = None
