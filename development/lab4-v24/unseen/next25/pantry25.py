"""Leave single-access ingredient aisles clear for a partner who has started supplying."""

from functools import lru_cache

from cross import predict
from dynamics import encode, step
from robust import journeys
from work13 import area, enact
import aisle25, rapid25, carriage25


@lru_cache(64)
def zone(k):
    if area(k) != 3 or len(k.onions) != 1:
        return
    adjacent, steps, branches = aisle25.lanes(k)
    faces = {k.onions[0] + d for d in steps if k.onions[0] + d in k.floor}
    for chain, depth, dist, _ in branches:
        inside = set(chain[:-1])
        if len(chain) < 3 or not faces or not faces <= inside:
            continue
        if max(depth[c] for c in faces) < 2:
            continue
        gate, entry = chain[-1], chain[-2]
        outside = journeys(k, 4 * gate, entry)
        if not all(
            any(c in outside for c in row) for row in (k.plates, k.goals, k.pots)
        ):
            continue
        pots = tuple(c for c in k.pots if c in outside)
        return adjacent, steps, gate, inside, entry, depth, dist, pots


def route(k, s, y, inside, entry, dest, avoid):
    # Prefer an outside face of the same pot. Never turn back into the aisle.
    options = []
    for blocked in (entry if s // 4 not in inside else -1, y, -1):
        paths = journeys(k, s, blocked)
        for c, priority, ready in dest:
            for end, seq in paths.get(c, ()):
                if end // 4 in inside:
                    continue
                u = s
                for a in seq:
                    q = k.moves[u][a]
                    if u // 4 not in inside and q // 4 in inside:
                        break
                    if avoid and q // 4 == y:
                        break
                    u = q
                else:
                    score = max(len(seq), ready + 1) + priority
                    a = 4 if seq == (5,) and ready > 0 else seq[0]
                    options.append((score, len(seq), seq, c, a))
        if options:
            return min(options)[-1]
        if not avoid:
            break


def step_aside(k, x, y, inside, gate, adjacent, steps):
    if x in inside:
        return
    if x != gate:
        if x not in adjacent[gate]:
            return
        if y in inside or y not in adjacent[x]:
            return 4
    candidates = [c for c in adjacent[x] if c not in inside and c != y]
    if not candidates:
        return
    c = min(
        candidates,
        key=lambda u: (
            u == gate,
            min(k.dist[b][4 * u] for b in k.plates),
            -len(adjacent[u]),
        ),
    )
    return steps.index(c - x)


class History:
    def __init__(self):
        self.z = None
        self.a = 4
        self.turn = self.last = self.wait = self.stuck = self.failures = 0
        self.taken = self.filled = self.active = False
        self.errors = [0, 0, 0]

    def see(self, k, z, i, inside, gate, dist):
        old = self.z
        self.z = z
        self.turn += 1
        j = 1 - i
        v = z[j + 2]
        y = z[j] // 4
        approaching = False
        if old is not None:
            for m in range(3):
                b = predict(k, old, j, m)
                end, _ = step(k, old, *((b, self.a) if i else (self.a, b)))
                self.errors[m] += int(end != z)
            if old[j] // 4 in inside and old[2 + j] == 1 and v == 3:
                self.taken = True
                self.last = self.turn
            if (
                old[2 + j] == 3
                and v == 1
                and any(t > 20 and u < t for t, u in zip(old[4], z[4]))
            ):
                self.filled = True
                self.last = self.turn
            if old[i + 2] != z[i + 2]:
                self.failures = 0
            intended = k.moves[old[i]][self.a] // 4
            self.failures = (
                self.failures + 1
                if intended != z[i] // 4
                else max(0, self.failures - 1)
            )
            self.stuck = self.stuck + 1 if old[j] // 4 == y else 0
            self.wait = max(0, self.wait - 1)
            approaching = dist[y] < dist[old[j] // 4]
        if y in inside and v in (1, 3):
            self.wait = max(self.wait, 6)
        if (
            v == 1
            and y not in inside
            and dist[y] <= 3
            and (dist[y] <= len(inside) and approaching or y == gate)
        ):
            self.wait = max(self.wait, dist[y] + 5)
        if (
            v in (5, 9)
            or self.stuck > 13
            or self.turn - self.last > 45
            and self.turn > 50
        ):
            self.wait = 0
        if self.taken and self.turn - self.last < 20 and v in (1, 3):
            self.wait = max(self.wait, 3)
        return approaching

    def accepts(self):
        # Prefer the existing joint search when a deterministic response model fits.
        n = self.turn - 1
        errors = min(self.errors)
        if self.active and errors < 0.085 * n:
            self.active = False
        if not self.active:
            if (
                n < 14
                or not self.taken
                or not self.filled
                or errors < max(5, 0.155 * n)
            ):
                return False
            self.active = True
        return n - self.last <= 47


def attempt(k, z, i, r, left):
    info = zone(k)
    if info is None or left < 3:
        return
    adjacent, steps, gate, inside, entry, depth, dist, pots = info
    incoming = r.see(k, z, i, inside, gate, dist)
    if not r.taken or r.failures >= 3:
        return
    s, q, h, v, timers, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    loaded = [(p, t) for p, t in zip(k.pots, timers) if t <= 20 and p in pots]
    guarded = r.wait > 0
    if h == 9:
        dest = [(c, 0, 0) for c in k.goals]
    elif h == 5 and loaded:
        dest = [(p, 0.6 * min(k.link[p, g] for g in k.goals), t) for p, t in loaded]
    elif h == 1 and (loaded or min(timers) == 21 and v == 3 and guarded):
        if v == 5 and len(loaded) == 1 or v == 9 and not guarded:
            return
        dest = [(c, 0, 0) for c in k.plates] + [
            (c, -1 if w == 5 else -30, 0) for c, w in it if w in (5, 9)
        ]
    elif guarded and h in (1, 5):
        if x in inside and (
            y in inside and depth[x] < depth[y] or y != gate and incoming
        ):
            closer = next(c for c in adjacent[x] if depth.get(c, 99) < depth[x])
            a = steps.index(closer - x)
        elif x == gate or x not in inside and y in inside:
            a = step_aside(k, x, y, inside, gate, adjacent, steps)
        else:
            return
        if a is not None and r.accepts():
            return a
        return
    else:
        return
    a = route(k, s, y, inside, entry, dest, r.failures > 0)
    if a is not None and r.accepts():
        return a


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if zone(e.k) is None:
        return aisle25.choose(e, obs, old)
    if not hasattr(e, "pantry25"):
        e.pantry25 = History()
    r = e.pantry25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
