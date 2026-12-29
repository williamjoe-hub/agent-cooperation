"""Allow two cooks to park pending ingredients without fixing a recipient.

This optional final pass preserves the first two searches in cadence24. A
counter can be used as a buffer by either cook. Receiving a shelved item
marks it as used for storage, so all non-delivery events advance progress.
"""

from functools import lru_cache
from heapq import heappop, heappush
import numpy as np
from dynamics import encode
from cadence24 import (
    Shift,
    Layout,
    market,
    room,
    rate,
    incident,
    INV,
    progress,
    bias,
    warm,
    improve,
)
from cadence24 import Team as Prior

# Each occupied site is a three-digit code ending in its item type.
# Put two codes in descending order so swapping cooks preserves occupancy.
DUAL = 1000000
PAIR = 1000


def second(s):
    return (abs(s) % DUAL) // PAIR


def quality(z):
    q = progress(z)
    if abs(z[-1]) >= DUAL:
        q += INV[second(z[-1]) % 10] + 1
    return q


def potential(z):
    q = bias(z)
    if abs(z[-1]) >= DUAL:
        q += INV[second(z[-1]) % 10] + 1
    return q


def pantry(k, arms, keep=1, items=(3, 5, 9), slack=5):
    added = {c for c, h, f, g in arms}
    avail = room(k, arms)
    result = []
    poses = {c: [s for s, d in k.dist[c].items() if d == 1] for c in k.counters}
    for h in items:
        source = {3: k.onions[0], 5: k.plates[0], 9: k.goals[0]}[h]
        for p in k.pots:
            ranks = []
            for c in k.counters:
                if c not in added and len(poses[c]) > avail:
                    continue
                for pos in poses[c]:
                    near = k.dist[p][pos]
                    far = k.dist[source][pos]
                    detour = far + near - k.link[source, p]
                    if near > 6 or far < 2 or detour > slack:
                        continue
                    q = (
                        0.85 * near
                        + 0.60 * detour
                        + 0.13 * abs(far - near)
                        - 0.1 * (c in added)
                    )
                    ranks.append((q, c, h, pos))
            seen = set()
            for _, c, h, pos in sorted(ranks):
                if c in seen:
                    continue
                if c not in added:
                    if len(poses[c]) > avail:
                        continue
                    avail -= len(poses[c])
                    added.add(c)
                seen.add(c)
                row = (c, h, pos, pos)
                if row not in result:
                    result.append(row)
                if len(seen) >= keep:
                    break
    return tuple(result)


def split(s):
    if s < DUAL:
        return (s,) if s else ()
    return ((s % DUAL) // PAIR, s % PAIR)


def pack(u, v):
    if u < v:
        u, v = v, u
    return DUAL + u * PAIR + v


class Depot(Shift):
    def __init__(self, k, arms, lag, gap, keep, count, allow, repeat):
        extra = pantry(k, arms, keep)
        super().__init__(k, arms + extra, lag, 3)
        self.stash = {3: (), 5: (), 9: ()}
        self.gap = gap
        self.count = count
        self.allow = allow
        self.margin = 2
        self.repeat = repeat
        take = {}
        put = {3: {}, 5: {}, 9: {}}
        for c, h, f, g in extra + arms:
            y = self.ix[f]
            code = (self.site[y] + 1) * 10 + h
            put[h][y] = (code, f == g)
            pick = take.setdefault(code, set())
            pick.add(self.ix[g])
        self.put = {
            h: tuple((y, s, m) for y, (s, m) in entries.items())
            for h, entries in put.items()
        }
        self.take = {code: tuple(sorted(rows)) for code, rows in take.items()}
        self.depot_cache = {}

    def local(self, a, v, w):
        if a == 3:
            if min(v, w) > 20 or max(v, w) < 6:
                return False
            if self.allow == 1 and max(v, w) > 21:
                return False
            return True
        if a == 5:
            if not 2 <= min(v, w) <= 20:
                return False
            return True
        return self.allow >= 2 or min(v, w) <= 20

    def jobs(self, a, b, v, w, s):
        s = abs(s)
        key = a, b, v, w, s
        cache = self.depot_cache
        entries = cache.get(key)
        if entries is not None:
            return entries
        if len(cache) > 24000:
            cache.clear()
        entries = cache[key] = self.options(a, b, v, w, s)
        return entries

    def options(self, a, b, v, w, s):
        current = split(s)
        pending = [q % 10 for q in current]
        out = []
        if a == 1:
            need = max(0, v - 20) + max(0, w - 20)
            hot = (v <= 20) + (w <= 20)
            have = (b % 10 == 3) + pending.count(3)
            bowls = (b % 10 == 5) + pending.count(5)
            if (
                need > have
                or (hot and have < 1)
                or (
                    have < 2
                    and self.count == 2
                    and min(v, w) <= 20
                    and max(v, w) > 7
                    and s
                    and self.repeat
                )
            ):
                out.extend((y, 0, 3, 0, s) for y in self.at[0])
            if hot > bowls or (not bowls and min(v, w) <= 21):
                out.extend((y, 0, 5, 0, s) for y in self.at[1])
            for q in current:
                h = q % 10
                if h == 5 and min(v, w) > 21:
                    continue
                if h == 3 and max(v, w) <= 20 and b % 10 != 5:
                    continue
                other = next((x for x in current if x != q), 0)
                out.extend((y, 0, h + 10, 0, other) for y in self.take[q])
            return out
        out.extend((y, d, t, j, s) for y, d, t, j, _ in super().jobs(a, b, v, w, 0))
        if a not in (3, 5, 9) or len(current) >= self.count:
            return out
        local = self.local(a, v, w)
        for y, q, is_local in self.put[a]:
            if is_local and not local:
                continue
            if s:
                if q // 10 == s // 10:
                    continue
                if a == 5 and 5 in pending:
                    continue
                value = pack(s, q)
            else:
                value = q
            out.append((y, 0, 1, 0, value))
        return out

    def edges(self, z):
        x, ms, a, b, v, w, s = z
        mask = ms >> self.n
        n = self.n
        A = self.jobs(a, b, v, w, s)
        B = self.jobs(b, a, v, w, -s)
        reach = self.addr(x, mask)
        l0 = l1 = 200
        if A and B:
            for y, rest, _, _, stock in A:
                if stock and not s:
                    continue
                d = reach[y][0] + 1
                val = rest if rest > d else d
                if val < l0:
                    l0 = val
            for y, rest, _, _, stock in B:
                if stock and not s:
                    continue
                d = reach[y + n][0] + 1
                val = rest if rest > d else d
                if val < l1:
                    l1 = val
        gap = self.gap
        for flip, tasks, flag, peer, other in ((0, A, 0, l1, b), (1, B, n, l0, a)):
            for y, rest, new, i, g in tasks:
                V = (23 if new == 9 else v - 1) if i == 1 else -1
                W = (23 if new == 9 else w - 1) if i == 2 else -1
                reward = int(i == 3)
                if flip and not rest and ms >> y & 1:
                    child = (
                        y,
                        1 << (n + x),
                        new,
                        other,
                        v if V < 0 else V,
                        w if W < 0 else W,
                        g,
                    )
                    yield child, 0, reward, 1
                limit = peer + gap
                if g and g != s:
                    limit = peer + self.margin
                if rest > limit or reach[y + flag][0] >= limit:
                    continue
                for d, out in self.after(x, mask, y + flag, rest):
                    if d > limit:
                        break
                    m = incident(v, d) if V < 0 else V
                    r = incident(w, d) if W < 0 else W
                    yield (y, out, new, other, m, r, g), d, reward, flip


def solve(states, edges, ptr, cap=31):
    """Minimize completion time for each remaining order count and physical role.

    Picking, passing and filling all increase the potential. Only a delivery
    can decrease it, and that edge uses the preceding order-count layer.
    """
    n = len(states)
    q = np.asarray([quality(z) for z in states], dtype=np.int32)
    src, dst, reward, d, flip = edges.T.copy()
    ptr = np.asarray(ptr, dtype=np.int32)
    elem = np.arange(len(edges), dtype=np.int64)
    cost = (d.astype(np.int64) << 32) + elem
    hi = np.r_[ptr[1:], len(edges)]
    levels = []
    indices = np.argsort(-q, kind="stable")
    seq = np.argsort(-q[src], kind="stable")
    counts = np.bincount(q)[::-1]
    start = acc = 0
    for num in counts:
        if not num:
            continue
        index = indices[start : start + num]
        start += num
        sizes = hi[index] - ptr[index]
        pos = np.cumsum(sizes) - sizes
        length = int(pos[-1] + sizes[-1])
        choose = seq[acc : acc + length]
        acc += length
        # If both cooks interact in one tick, player zero acts first.
        disallow = d[choose] == 0
        base = (dst[choose] - reward[choose] * n) * 2
        off = np.column_stack((base + flip[choose], base + 1 - flip[choose]))
        weight = np.column_stack((cost[choose], cost[choose] + disallow * (900 << 32)))
        levels.append((index, off, weight, pos))
    size = (cap + 2, n, 2)
    eta = np.full(size, 10000, dtype=np.int32)
    first = np.full(size, -1, dtype=np.int32)
    eta[:2] = 0
    tab = eta.ravel()
    for j in range(2, cap + 2):
        for index, offset, weight, start in levels:
            val = tab[j * n * 2 + offset].astype(np.int64)
            val = (val << 32) + weight
            mins = np.minimum.reduceat(val, start)
            eta[j, index] = np.minimum(mins >> 32, 10000)
            first[j, index] = mins & 0xFFFFFFFF
        if eta[j].min() > 400:
            break
    return eta[1 : j + 1], first[1 : j + 1]


class FinalGraph(Layout):
    def __init__(self, k):
        self.k = k
        self.beta = rate(k) * 1.12
        shared = any(sum(d == 1 for d in k.dist[c].values()) > 1 for c in k.counters)
        if shared:
            self.net = c = Depot(
                k, market(k, 1), 2, 4, keep=1, count=2, repeat=1, allow=1
            )
        else:
            self.net = c = Depot(k, (), 2, 4, keep=2, count=1, repeat=0, allow=2)
        self.states = []
        self.index = {}
        self.offer = {}
        self.queue = []
        self.pending = []
        self.ptr = []
        self.eta = None
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x] != c.cell[p]:
                    z = (x, 1 << (p + c.n), 3, 1, 23, 23, 0)
                    self.offer[z] = -1e6
                    heappush(self.queue, (-1e6, 0, 0, z))

    def finish(self):
        if self.eta is None:
            self.connect()
            self.eta, self.policy = solve(self.states, self.edges, self.ptr)
            self.ptr = None

    def advance(self, limit):
        if self.eta is not None or self.queue is None:
            return
        limit = min(limit, self.CAP)
        offer, queue, states = self.offer, self.queue, self.states
        index, pending, ptr = self.index, self.pending, self.ptr
        beta = self.beta
        edges = self.net.edges
        while queue and len(states) < limit:
            _, t, n, z = heappop(queue)
            if z in index:
                continue
            index[z] = len(states)
            states.append(z)
            ptr.append(len(pending))
            used = set()
            for child, d, r, flip in edges(z):
                if child in used:
                    continue
                used.add(child)
                if child not in index:
                    tt, nn = t + d, n + r
                    rank = tt - beta * (nn + potential(child) / 27)
                    if rank < offer.get(child, 1e6):
                        offer[child] = rank
                        heappush(queue, (rank, tt, nn, child))
                pending.append((child, r, d, flip))


@lru_cache(1)
def final_layout(k):
    return FinalGraph(k)


STAGES = {21: 8000, 22: 25000, 23: 44000, 24: 62000, 25: 81000, 26: -1}


class Team(Prior):
    def pair(self, obs):
        t = obs["step"]
        if 21 <= t <= 27 and getattr(self, "future", None) and t < len(self.actions):
            plan = final_layout(self.k)
            if t in STAGES:
                warm(plan, STAGES[t])
            else:
                plan.finish()
                old = self.actions[t:]
                path = improve(plan, encode(self.k, obs), old, 400 - t, self.option)
                if path is not old:
                    self.actions = self.actions[:t] + path
        return super().pair(obs)
