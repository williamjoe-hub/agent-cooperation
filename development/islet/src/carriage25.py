"""Reuse complete transfer legs across the event searches for each connected layout."""

from functools import lru_cache
from operator import itemgetter
from freight24 import (
    History as Freight,
    layout,
    partner,
    path,
    targets,
    stock_value,
    kind,
)
from cross import Cross, predict
from dynamics import step, advance17
import express25


def expand(k, i, z, style):
    j = 1 - i
    s, q, h, v, ts, it = z[i], z[j], z[2 + i], z[2 + j], z[4], z[5]
    geo = layout(k)
    sites = targets(k, s, h, v, ts, it)
    legacy = Cross.options17(k, i, True, z)
    sites += tuple(c for c in legacy if c not in sites)
    face = s // 4 + (-k.w, k.w, 1, -1)[s % 4]
    if face in k.counters and len(sites) > 1:
        sites = tuple(c for c in sites if c != face)
    candidates = [(c, f, b) for c in sites for f, b in geo.faces[c]]
    if not candidates:
        return ()
    cap = max(k.dist[c][s] for c in sites) + 4
    if h == 5:
        cap = max(cap, min(24, min(ts) + 5))
    if h == 3 and max(ts) <= 20:
        cap = max(cap, min(24, min(ts) + 4))
    previous = 0
    bits = 1 << (s // 4)
    hist = []
    earned = 0
    w = k.w
    out = []
    delay = 0
    for tick in range(min(cap, 26)):
        a, qn, vn, tn, inn, r = partner(k, q, v, h, ts, it, style)
        nextcell = 1 << (qn // 4)
        live = bits & ~nextcell
        if not live:
            a = 4
            qn, vn, tn, inn, r = q, v, advance17(ts), it, 0
            delay += 1
            nextcell = 1 << (qn // 4)
            live = bits
        faceable = previous & bits
        if not tick or faceable:
            for candidate in candidates[:]:
                c, f, b = candidate
                if not (faceable & b or not tick and s == f):
                    continue
                if b & nextcell:
                    if qn // 4 == q // 4:
                        continue
                    act = 4
                else:
                    act = a
                if c in k.pots and h == 5 and ts[k.pots.index(c)] > 0:
                    continue
                base = (q, f, v, h, ts, it) if i else (f, q, h, v, ts, it)
                end, n = step(k, base, *((act, 5) if i else (5, act)))
                if end[2 + i] != h:
                    moves = path(geo, hist, f)
                    out.append((end, earned + n, moves, delay + (act != a)))
                    candidates.remove(candidate)
                elif c not in k.pots or h == 3 and ts[k.pots.index(c)] > 10:
                    candidates.remove(candidate)
        if not candidates:
            break
        hist.append(live)
        previous = live
        bits = (
            (live | (live << 1) | (live >> 1) | (live << w) | (live >> w))
            & geo.floor
            & ~nextcell
        )
        q, v, ts, it = qn, vn, tn, inn
        earned += r
    used = {row[0] for row in out}
    for c in sites:
        end, n, seq, _ = express25.leg(k, i, style, True, z, c)
        if end[2 + i] != h and end not in used:
            out.append((end, n, seq, 0))
    return tuple(out)


class Book:
    def __init__(self, k, i, style):
        self.k = k
        self.i = i
        self.style = style
        self.clear()

    def clear(self):
        self.ids = {}
        self.states = []
        self.values = []
        self.edges = []

    def add(self, z):
        idx = len(self.states)
        self.ids[z] = idx
        self.states.append(z)
        self.values.append(stock_value(self.k, z))
        self.edges.append(None)
        return idx

    def index(self, idx):
        transitions = []
        for end, n, seq, delay in expand(self.k, self.i, self.states[idx], self.style):
            child = self.ids.get(end)
            if child is None:
                child = self.add(end)
            transitions.append(
                (child, n, len(seq), seq, 0.005 * delay, self.values[child])
            )
        self.edges[idx] = tuple(transitions)
        return transitions


book = lru_cache(2)(Book)


@lru_cache(1536)
def search(k, i, z, style, left):
    g = book(k, i, style)
    if len(g.states) > 42000:
        g.clear()
    root = g.ids.get(z)
    if root is None:
        root = g.add(z)
    horizon = min(121, left)
    cost = 1.0 / layout(k).mean
    grid = [{} for _ in range(horizon + 1)]
    grid[0][root] = (0.0, root, 0, 0, 0.0, None, None)
    best = -1e9
    chosen = None
    success = (0, -1000)
    seen = [{} for _ in range(2 * horizon + 60)]
    key = itemgetter(0)
    for d, bucket in enumerate(grid):
        if not bucket:
            continue
        for node in sorted(bucket.values(), key=key, reverse=True)[:11]:
            _, idx, count, elapsed, bonus, _, _ = node
            visited = seen[count]
            if visited.get(idx, 999) <= elapsed:
                continue
            visited[idx] = elapsed
            val = g.values[idx]
            edges = g.edges[idx]
            if edges is None:
                edges = g.index(idx)
            for child, n, dt, seq, fee, value in edges:
                t = elapsed + dt
                total = count + n
                if seen[total].get(child, 999) <= t:
                    continue
                if t <= left and n and (total, -t) > success:
                    success = total, -t
                    if horizon == left:
                        chosen = node, seq
                adv = bonus + 0.0025 * (horizon - t) * (n + value - val) - fee
                rank = total + value + adv - t * cost
                if t >= horizon:
                    if horizon == left and success[0]:
                        continue
                    if rank > best:
                        best = rank
                        chosen = node, seq
                    continue
                p = max(d + 1, t // 5)
                if p >= len(grid):
                    continue
                dest = grid[p]
                found = dest.get(child)
                if found is None or found[0] < rank:
                    dest[child] = rank, child, total, t, adv, node, seq
        grid[d] = None
    if chosen is None:
        return ()
    node, seq = chosen
    reversed_chunks = [seq]
    while node[5] is not None:
        reversed_chunks.append(node[6])
        node = node[5]
    return tuple(a for chunk in reversed(reversed_chunks) for a in chunk)


class Indexed(Freight):
    def plan(self, k, z, i, h, relay):
        if not relay:
            return super().plan(k, z, i, h, relay)
        if (
            not self.active
            or self.n < 12
            or self.revisit[z] >= 3
            or self.n < self.until
        ):
            self.route.clear()
            return
        if self.route and self.route[-1][0] != z:
            self.route.clear()
        if not self.route:
            seq = search(k, i, z, self.style, min(122, h))
            if not seq:
                return
            v = z
            for a in seq[:24]:
                self.route.append((v, a))
                b = predict(k, v, 1 - i, self.style)
                v, _ = step(k, v, *((b, a) if i else (a, b)))
            self.route.reverse()
        return self.route.pop()[1]


def enable(e):
    if not hasattr(e, "freight24") and kind(e.k) == 2:
        e.freight24 = Indexed()


def choose(e, obs, old):
    import rapid25

    enable(e)
    rapid25.enable(e)
    return express25.choose(e, obs, old)
