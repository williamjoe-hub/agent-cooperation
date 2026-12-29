"""Schedule a complete order through a narrow map when normal cooperation breaks down."""

from functools import lru_cache
from dynamics import encode
from work13 import area
from robust import journeys


@lru_cache(256)
def shelves(k, p):
    # Find counters where a round trip on each side is faster than carrying
    # a second onion all the way through the doorway.
    a = k.onions[0]
    candidates = []
    for c in k.counters:
        cost = k.link[a, c] + k.link[c, a] + k.link[p, c] + k.link[c, p]
        if cost < k.link[p, a] + k.link[a, p] and sum(v == 1 for v in k.dist[c].values()) > 1:
            candidates.append((cost, c))
    return tuple(c for _, c in sorted(candidates)[:4])


@lru_cache(8192)
def order(k, s, x, ts, items, block):
    # Minimise time to service over both pots, all interaction faces, and
    # up to two staged onions. Staging is permitted only before crossing.
    best = (999, ())
    a, b, g = k.onions[0], k.plates[0], k.goals[0]
    stock = dict(items)
    plates = (b,) + tuple(c for c, h in items if h == 5)
    loose = tuple(c for c, h in items if h == 3)
    if len(loose) > 4:
        # Cap the search when a partner has littered the kitchen.
        loose = tuple(
            sorted(loose, key=lambda c: k.dist[c][s] + min(k.link[c, p] for p in k.pots))[:4]
        )
    soups = tuple(c for c, h in items if h == 9)

    def access(q, f):
        return journeys(k, q, block).get(f, ())

    def reach(q):
        return min((len(path) for _, path in access(q, g)), default=999)

    def add(row):
        nonlocal best
        if row[0] < best[0]:
            best = row

    def legs(q, c):
        for face, path in access(q, c):
            yield face, len(path), (c, face)

    if x == 9:
        for v, d, o in legs(s, g):
            add((d, o))
        return best
    if x == 1 and soups:
        for f in soups:
            for q, d, r in legs(s, f):
                add((d + reach(q), r))
        if best[0] < 999:
            return best
    for p, t in zip(k.pots, ts):
        if p not in journeys(k, s, block):
            continue
        ready = t <= 20
        if ready and x == 5:
            for q, d, r in legs(s, p):
                add((max(t + 1, d) + reach(q), r))
            continue
        if not ready and min(ts) <= 20:
            continue
        slots = shelves(k, p)

        @lru_cache(None)
        def fill(q, h, n, stocked, delay, stage):
            out = (999, ())
            if not n:
                for f in plates:
                    for mid, d, r in legs(q, f):
                        for v, m, _ in legs(mid, p):
                            score = max(delay + 1, d + m) + reach(v)
                            if score < out[0]:
                                out = (score, r)
                return out

            def advance(c, hand, need, stock2, can_stage):
                nonlocal out
                for end, d, r in legs(q, c):
                    if d >= out[0]:
                        continue
                    after, _ = fill(end, hand, need, stock2, 19 if not need else 0, can_stage)
                    if after + d < out[0]:
                        out = (after + d, r)

            if h == 3:
                advance(p, 1, n - 1, stocked, False)
                if stage and n > len(stocked) + 1:
                    for c in slots:
                        if c not in stock and c not in stocked:
                            advance(c, 1, n, tuple(sorted(stocked + (c,))), True)
            else:
                advance(a, 3, n, stocked, stage)
                for c in stocked:
                    advance(c, 3, n, tuple(v for v in stocked if v != c), False)
            return out

        if (ready and x == 3) or (not ready and x == 5):
            empty = [
                (len(path), c, f)
                for c in k.counters
                if c not in stock
                for f, path in access(s, c)
            ]
            for d, c, f in sorted(empty)[:3]:
                dist, _ = fill(f, 1, max(0, t - 20), loose, max(0, t - d) if ready else 0, True)
                add((dist + d, (c, f)))
        else:
            add(fill(s, x, max(0, t - 20), loose, t if ready else 0, True))
        fill.cache_clear()
    return best


class Watch:
    def __init__(self):
        self.z = None
        self.idle = self.since = self.rest = self.flat = self.age = self.work = self.blocks = 0
        self.tag = self.job = None
        self.run = False
        self.times = 0
        self.st = self.claim = self.close = self.safe = 0
        self.bypass = -1

    def see(self, z, i):
        o = self.z
        self.z = z
        if o is None:
            return
        a, b = o[3 - i], z[3 - i]
        self.age += 1
        self.idle = self.idle + 1 if a == b else 0
        self.rest = self.rest + 1 if o[1 - i] // 4 == z[1 - i] // 4 else 0
        self.flat = self.flat + 1 if o[4] == z[4] else 0
        self.since += 1
        if a != b and a != 1 and o[5] == z[5]:
            self.work += 1
            self.since = 0

    def activate(self, k, z, i, zone, unseen):
        if zone == 3 and not unseen:
            other = k.dist[k.onions[0]][z[1 - i]]
            own = k.dist[k.onions[0]][z[i]]
            near = k.dist[k.goals[0]][z[1 - i]]
            self.close = self.close + 1 if near <= 7 else 0
            shelter = (
                self.idle >= 39
                and self.rest >= 6
                and other >= 10
                and near > 7
                and self.work <= self.age / 65
            )
            # Check access from both sides of the wall. A permanently occupied
            # shelf face makes an apparent shortcut unusable.
            if shelter and own <= 5 and min(z[4]) >= 21 and z[i + 2] in (1, 3):
                self.bypass = z[1 - i] // 4
                self.safe = self.age + 43
            if self.safe > self.age and z[1 - i] // 4 == self.bypass and min(z[4]) >= 21:
                self.run = True
                return True
            # Recover abandoned soup or take over an unserved pot. Expire
            # the role if the teammate resumes productive work.
            if z[3 - i] == 9 and self.idle >= 14 or any(v == 9 for c, v in z[5]):
                self.claim = self.age + 36
            if (
                self.idle >= 20
                and self.flat >= 22
                and min(z[4]) == 0
                and near <= 6
                and z[i + 2] != 9
            ):
                self.claim = self.age + 26
            if self.claim > self.age:
                self.run = True
                return True
            if self.run and (
                self.age - self.st > 50
                or min(z[4]) <= 20
                or self.flat > 30
                or self.since <= 3
                or k.dist[k.goals[0]][z[1 - i]] > 9
            ):
                self.run = False
                self.job = None
            # Only stage while the teammate has stayed near service and has
            # made few deliveries or deposits, leaving both shelves clear.
            if (
                not self.run
                and self.idle >= 26
                and self.close >= 16
                and other >= 12
                and own <= 7
                and self.work <= self.age / 64
                and k.dist[k.goals[0]][z[1 - i]] <= 7
                and min(z[4]) >= 21
                and z[i + 2] in (1, 3)
            ):
                self.st = self.age
                self.run = True
        elif not self.run:
            # In kitchens with other resource arrangements, wait for both
            # an unattended cooked pot and a stationary teammate before switching.
            self.run = (
                self.idle >= 56
                and self.flat >= 15
                and self.rest >= 18
                and z[i + 2] != 9
                and min(z[4]) == 0
                and self.work <= self.age / 14
            )

        return self.run

    def action(self, k, z, i):
        s, q, x, ts, it = z[i], z[1 - i], z[i + 2], z[4], z[5]
        key = (x, tuple(max(v, 20) for v in ts), it)
        if x in (3, 5) and any(h == 9 for _, h in it):
            grid = journeys(k, s, q // 4)
            drops = [
                (len(path), path[0])
                for c in k.counters
                if c not in dict(it)
                for f, path in grid.get(c, ())
            ]
            if drops:
                return min(drops)[1]
        if self.tag != key or not self.job:
            self.blocks = 0
            self.tag = key
            block = q // 4 if self.safe > self.age else -1
            self.job = order(k, s, x, ts, it, block)[1]
            if not self.job and block != -1:
                self.job = order(k, s, x, ts, it, -1)[1]
            self.expect = None
            self.ban = -1
            self.wait = 0
            self.visits = {}
            self.path = []
            self.bumps = 0
        if not self.job:
            return None
        c, face = self.job
        if self.blocks >= 4 and self.wait % 6 == 0 or self.wait >= 24 and self.wait % 11 == 0:
            alt = order(k, s, x, ts, it, q // 4)[1]
            if alt:
                self.job = (c, face) = alt
        if face == s:
            if x == 5 and c in k.pots and ts[k.pots.index(c)] > 0:
                return 4
            return 5
        b = q // 4
        a = s // 4
        self.wait += 1
        if self.expect is not None and self.expect != a:
            self.blocks += 1
            self.ban = self.expect
        else:
            self.ban = -1
        self.expect = None

        def follow(u):
            self.expect = k.moves[s][u] // 4
            return u

        direct = next(path for f, path in journeys(k, s, -1)[c] if f == face)
        if x == 5 and c in k.pots and ts[k.pots.index(c)] > len(direct):
            return 4
        if self.path:
            expected, move = self.path.pop(0)
            if a == expected:
                return follow(move)
            self.path = []
        prior = self.visits.get((a, b), 0)
        self.visits[a, b] = prior + 1
        if self.ban != -1:
            self.bumps += 1
        if self.ban != -1 and self.ban != b and self.bumps % 4 == 1:
            return 4
        free = journeys(k, s, b)
        if c in free:
            alt = free[c]
            for f, path in alt:
                if f == face and len(path) <= len(direct) + 3:
                    if prior >= 2 and (self.wait + prior) % 3 == 1:
                        return 4
                    if prior >= 3 and self.wait % 3 == 1:
                        cand = [j for j, u in enumerate(k.moves[s][:4]) if u // 4 not in (a, b)]
                        if cand:
                            return follow(cand[self.wait % len(cand)])
                    return follow(path[0])
            if self.blocks >= 4 or self.rest >= 4:
                self.job = c, alt[0][0]
                return follow(alt[0][1][0])
        if self.blocks >= 2 and self.wait >= 3:
            if b == face // 4:
                ways = [u // 4 for u in k.moves[q][:4] if u // 4 != b]
                if ways:
                    slot = ways[(self.wait // 13) % len(ways)]
                    if a == slot:
                        return follow(direct[0])
                    alternative = paths(k, s, b).get(slot)
                    if alternative:
                        return follow(alternative[0])
            if self.blocks % 3 == 2:
                # Retreat to the nearest side branch, giving the other cook
                # a clear run through the passage.
                candidates = []
                for cell, path in paths(k, s, b).items():
                    if not path or len(path) > 8:
                        continue
                    delta = path[-1]
                    start = 4 * cell
                    if k.moves[start][delta] // 4 == cell:
                        side = 0
                    else:
                        side = 2
                    bends = sum(u // 4 != cell for u in k.moves[start][:4])
                    d = k.dist[c][start]
                    if d < k.dist[c][s]:
                        continue
                    cand = (len(path) + side - 0.25 * bends, path)
                    candidates.append(cand)
                if candidates:
                    choices = sorted(candidates)
                    path = choices[(self.blocks // 3) % min(4, len(choices))][1]
                    p = s
                    for m in path + (4,) * (3 + self.blocks % 5):
                        self.path.append((p // 4, m))
                        p = k.moves[p][m]
                    self.blocks += 1
                    return follow(self.path.pop(0)[1])
        return follow(direct[0])


@lru_cache(1024)
def paths(k, s, block):
    out = {s // 4: ()}
    q = [s]
    for u in q:
        for a, v in enumerate(k.moves[u][:4]):
            if v // 4 != block and v // 4 not in out:
                out[v // 4] = out[u // 4] + (a,)
                q.append(v)
    return out


def choose(e, obs, old):
    k, i = e.k, e.role
    zone = area(k)
    if e.active or zone not in (2, 3):
        return old(e, obs)
    if not hasattr(e, "rescue20"):
        e.rescue20 = Watch()
    r = e.rescue20
    z = encode(k, obs)
    r.see(z, i)
    if r.activate(k, z, i, zone, e.response.unseen):
        a = r.action(k, z, i)
        if a is not None:
            r.times += 1
            return a
    return old(e, obs)
