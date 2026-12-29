"""Deadline protection via exact empty-hand, plate, soup and counter routes."""

from work13 import area, enact
from functools import lru_cache
from dynamics import step, encode
from robust import journeys
import crossing24


class Log:
    def __init__(self):
        self.a = 4
        self.baseline = None
        self.prev = None
        self.same = self.frozen = self.clash = 0
        self.go = False
        self.job = None

    def see(self, k, z, i):
        old = self.prev
        self.prev = z
        if old is None:
            return
        self.same = self.same + 1 if old[3 - i] == z[3 - i] else 0
        self.frozen = self.frozen + 1 if old[1 - i] // 4 == z[1 - i] // 4 else 0
        self.clash = self.clash + 1 if k.moves[old[i]][self.a] // 4 != z[i] // 4 else 0


def extend(k, starts, sites, b):
    """Compose complete interaction paths. Keep the shortest to each pose."""
    best = {}
    for start, path in starts.items():
        d = journeys(k, start, b)
        for c in sites:
            for end, m in d.get(c, ()):
                if end not in best or len(best[end]) > len(path) + len(m):
                    best[end] = path + m
    return best


@lru_cache(4096)
def pickup(k, s, w, it, free, b):
    starts = {s: ()}
    if w == 3:
        allowed = free + tuple(c for c in k.counters if c not in dict(it))
        starts = extend(k, starts, allowed, b)
    if w in (1, 3):
        starts = extend(k, starts, k.plates + tuple(c for c, v in it if v == 5), b)
    return starts


@lru_cache(4096)
def final(k, s, b):
    legs = extend(k, {s: ()}, k.goals, b)
    return min(legs.values(), key=len, default=None)


@lru_cache(8192)
def meal(k, s, w, p, it, free, b):
    starts = pickup(k, s, w, it, free if w == 3 else (), b)
    options = []
    for f, pre in extend(k, starts, (p,), b).items():
        tail = final(k, f, b)
        if tail:
            options.append((pre, tail))
    return tuple(options)


@lru_cache(16384)
def orders(k, s, w, ts, it, b):
    """Fastest direct route to each soup visible now, accounting for cooking."""
    out = {}
    if w == 9:
        path = final(k, s, b)
        if path:
            out[-1] = path
        return out
    if w == 1:
        for c, v in it:
            if v != 9:
                continue
            for f, pre in journeys(k, s, b).get(c, ()):
                tail = final(k, f, b)
                if tail and (c not in out or len(pre) + len(tail) < len(out[c])):
                    out[c] = pre + tail
    if min(ts) > 20:
        return out
    free = tuple(c for c, t in zip(k.pots, ts) if t > 20)
    for p, t in zip(k.pots, ts):
        if t > 20:
            continue
        for pre, tail in meal(k, s, w, p, it, free, b):
            length = max(t + 1, len(pre)) + len(tail)
            if p not in out or length < len(out[p]):
                out[p] = pre[:-1] + (4,) * max(0, t + 1 - len(pre)) + pre[-1:] + tail
    return out


def trips(k, z, i, b=-1):
    return orders(k, z[i], z[i + 2], z[4], z[5], b)


def choose_pair(k, z, i, watch, h):
    ours = trips(k, z, i)
    theirs = trips(k, z, 1 - i)
    hand = z[i + 2]
    v = z[3 - i]
    alive = watch.frozen < 6 and watch.same < 21
    first = min(
        ((len(path), c, path) for c, path in theirs.items() if len(path) <= h),
        default=None,
    )
    rows = []
    for c, path in ours.items():
        if len(path) > h:
            continue
        other = False
        if c != -1 and first and c == first[1]:
            other = (
                alive
                and v in (5, 9)
                and hand != 9
                and first[0] < len(path) - int(hand == 5)
            )
        if (
            watch.clash
            or watch.frozen >= 4
            or k.moves[z[i]][path[0]] // 4 == z[1 - i] // 4
        ):
            bypass = trips(k, z, i, z[1 - i] // 4).get(c)
            if bypass and len(bypass) <= h:
                path = bypass
        also = first and (first[1] != c or c == -1)
        rows.append(
            (
                len(path) + 30 * other - 20 * bool(also) - 2 * (c == watch.job),
                c,
                path,
                other,
            )
        )
    solo = None
    if rows:
        _, c, path, other = min(rows)
        if not other or watch.go:
            solo = (c, path)
    return solo, first


def divert(k, z, i, peer):
    s, q = z[i], z[1 - i]
    future = [q // 4]
    for b in peer[:6]:
        q = k.moves[q][b]
        future.append(q // 4)
    if s // 4 not in future[1:4]:
        return 4
    opts = []
    for a, v in enumerate(k.moves[s][:4]):
        if v // 4 == s // 4 or v // 4 in future[:2]:
            continue
        where = v // 4
        free = where not in future
        degree = sum(n // 4 != where for n in k.moves[v][:4])
        opts.append((-5 * free - degree, a))
    return min(opts)[1] if opts else 4


def response(k, z, i, h, watch):
    """Act only if another step would leave too little time for this order."""
    if area(k) < 0:
        return
    watch.see(k, z, i)
    if h > 24 or (
        min(z[4]) > 20 and 9 not in z[2:4] and not any(w == 9 for c, w in z[5])
    ):
        return 4 if watch.go else None
    solo, peer = choose_pair(k, z, i, watch, h)
    a = watch.baseline
    q = z[1 - i]
    if solo is not None:
        c, path = solo
        action = path[0]
        if not watch.go:
            if a == action:
                return
            if z[3 - i] == 9 and z[i + 2] != 9 and peer and len(peer[2]) == h:
                if k.moves[z[i]][action] // 4 == k.moves[q][peer[2][0]] // 4:
                    return
            b = peer[2][0] if peer and z[3 - i] in (5, 9) and watch.frozen <= 3 else 4
            cont, r = step(k, z, *((b, a) if i else (a, b)))
            if cont[i + 2] == 1 and z[2 + i] == 9 and r:
                return
            if c in k.pots and cont[2 + i] == 9 and z[2 + i] == 5:
                return
            still = trips(k, cont, i).get(c)
            if still and len(still) <= h - 1:
                return
            if k.moves[z[i]][action] // 4 == q // 4 and b == 4:
                return
        watch.go = True
        watch.job = c
        return action
    if peer and z[3 - i] in (5, 9):
        path = peer[2]
        if watch.go:
            return divert(k, z, i, path)
    if watch.go:
        return 4


def choose(e, obs, old):
    # At most 21 earlier observations are needed for the final 24 steps.
    if obs["remaining"] > 45:
        return crossing24.choose(e, obs, old)
    if area(e.k) < 0:
        return old(e, obs)
    if not hasattr(e, "lastcall24"):
        e.lastcall24 = Log()
    watch = e.lastcall24
    prior = None if watch.go else crossing24.choose(e, obs, old)
    watch.baseline = prior
    u = response(e.k, encode(e.k, obs), e.role, obs["remaining"], watch)
    watch.a = prior if u is None else enact(e, u)
    return watch.a
