"""Plan cooperative event schedules over sets of collision-free joint poses.

A state stores the last actor's pose, compatible positions of the other
cook, the two inventories, pot timers, and at most one outstanding pass.
Only the static interaction graph is warmed across the opening moves.
"""

from functools import lru_cache
from array import array
from heapq import heappush, heappop
import numpy as np
from dynamics import step, encode, decode
from joint11 import options
from transfer8 import eligible, realized
from early24 import Team as Prior


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask -= b


class Motion:
    def __init__(self, k, shelves=()):
        self.k = k
        sites = k.onions + k.plates + k.goals + k.pots + tuple(shelves)
        faces = [s for c in sites for s, d in k.dist[c].items() if d == 1]
        actual = {s: i for i, s in enumerate(faces)}
        self.site = [
            j for j, c in enumerate(sites) for s, d in k.dist[c].items() if d == 1
        ]
        self.at = tuple(
            tuple(i for i, c in enumerate(self.site) if c == r)
            for r in range(len(sites))
        )
        cells = tuple(sorted(k.floor))
        self.n = nf = len(faces)
        poses = faces.copy()
        self.ix = ix = {}
        for p in cells:
            low = 4 * p
            anon = next((s for s in range(low, low + 4) if s not in actual), None)
            if anon is not None:
                poses.append(anon)
            for s in range(low, low + 4):
                ix[s] = actual.get(s, len(poses) - 1)
        self.cell = cell = [s // 4 for s in poses]
        P = self.P = len(poses)

        self.moves = move = []
        for s in poses:
            acts = {}
            for a in (4, 0, 1, 2, 3):
                acts.setdefault(ix[k.moves[s][a]], a)
            move.append(tuple(acts.items()))
        pairs = [(i, j) for i in range(P) for j in range(P) if cell[i] != cell[j]]
        rows = self.rows = [[-1] * P for i in range(P)]
        for i, (a, b) in enumerate(pairs):
            rows[a][b] = i
        self.succ = succ = []
        nxt, ptr = [], []
        for i, j in pairs:
            ptr.append(len(nxt))
            edges = tuple(
                (rows[x][y], a, b)
                for x, a in move[i]
                for y, b in move[j]
                if cell[x] != cell[y] and (cell[x] != cell[j] or cell[y] != cell[i])
            )
            nxt.extend(e[0] for e in edges)
            succ.append(edges)
        self.step = step = []
        for fixed in range(nf):
            step.append(
                tuple(
                    sum(1 << y for y, a in move[i] if cell[y] != cell[fixed])
                    for i in range(P)
                )
            )
        self.shift_cache = {}
        self.addr_cache = {}
        self.rev = np.asarray([rows[j][i] for i, j in pairs], dtype=np.int32)
        # R[i, x, t] is the peer pose mask after t movement ticks from
        # joint pose i, conditional on this actor ending at station pose x.
        # Reverse the actors to query the same table for the other cook.
        a = np.zeros((len(pairs), nf), dtype=np.uint64)
        for i, (x, y) in enumerate(pairs):
            if x < nf:
                a[i, x] = 1 << y
        ptr = np.asarray(ptr)
        nxt = np.asarray(nxt)
        tab = [a]
        for _ in range(40):
            b = np.bitwise_or.reduceat(a[nxt], ptr, axis=0)
            if np.array_equal(a, b):
                break
            tab.append(b)
            a = b
        self.R = np.stack(tab, axis=2)
        self.limit = len(tab) - 1

    def shift(self, i, mask):
        key = (i, mask)
        cached = self.shift_cache.get(key)
        if cached is not None:
            return cached
        if len(self.shift_cache) >= 32000:
            self.shift_cache.clear()

        arr = self.step[i]
        y = 0
        while mask:
            b = mask & -mask
            y |= arr[b.bit_length() - 1]
            mask -= b
        self.shift_cache[key] = y
        return y

    def addr(self, x, mask):
        key = (x, mask)
        cached = self.addr_cache.get(key)
        if cached is not None:
            return cached
        if len(self.addr_cache) >= 8000:
            self.addr_cache.clear()

        rows = self.rows[x]
        if mask & (mask - 1):
            ix = [rows[y] for y in bits(mask)]
            seq = [
                np.bitwise_or.reduce(self.R[idx], axis=0) for idx in (ix, self.rev[ix])
            ]
        else:
            i = rows[mask.bit_length() - 1]
            seq = [self.R[i], self.R[self.rev[i]]]
        arr = np.concatenate(seq)
        result = tuple(
            (i, j.tolist())
            for i, j in zip(map(int, arr.astype(bool).argmax(axis=1)), arr)
        )

        self.addr_cache[key] = result
        return result

    def extract(self, x, mask, target, d, peer, same):
        """Return the preceding peer pose and a compatible movement sequence."""
        y = target % self.n
        m = min(self.limit, d - 1)
        for z in bits(mask):
            i = self.rows[x][z]
            a = int(self.R[i if target < self.n else self.rev[i], y, m])
            if same:
                if a >> peer & 1:
                    v, last = peer, 5
                    break
            else:
                v = next((u for u in bits(a) if self.step[y][u] >> peer & 1), None)
                if v is not None:
                    last = next(act for q, act in self.moves[v] if q == peer)
                    break
        else:
            raise AssertionError((x, mask, target, d, peer, same))
        initial = z
        seq = [(4, 4)] * (d - 1 - m)
        for j in range(m - 1, -1, -1):
            for p, a, b in self.succ[i]:
                if int(self.R[p if target < self.n else self.rev[p], y, j]) >> v & 1:
                    seq.append((a, b))
                    i = p
                    break
            else:
                raise AssertionError((i, target, v, j))
        seq.append((5, last) if target < self.n else (last, 5))
        return initial, seq


INV = (0, 0, 0, 3, 0, 3, 0, 0, 0, 24, 0, 0, 0, 5, 0, 5, 0, 0, 0, 26)
POT = (18,) * 21 + (12, 6, 0)


def progress(z):
    x, m, a, b, v, w, s = z
    return INV[a] + INV[b] + POT[v] + POT[w] + (INV[abs(s) % 10] + 1 if s else 0)


def clock(v):
    return v if v > 20 else v + 1


def incident(v, d):
    return v if v > 20 else max(0, v - d)


def market(k, limit=2, slack=2):
    avail = [c for _, c, ok in options(k) if ok]
    if not avail:
        return ()
    entries = []
    for h, src, dst in (
        (3, k.onions, k.pots),
        (5, k.plates, k.pots),
        (9, k.pots, k.goals),
    ):
        for p in src:
            for q in dst:
                arms = []
                for c in avail:
                    sites = [s for s, d in k.dist[c].items() if d == 1]
                    for f in sites:
                        for g in sites:
                            if f == g:
                                continue
                            L = k.dist[p][f]
                            R = k.dist[q][g]
                            val = L + R - k.link[p, q]
                            if val > slack:
                                continue
                            merit = val + 0.19 * abs(L - R)
                            arms.append((merit, (c, h, f, g)))
                for _, rec in sorted(arms)[:limit]:
                    if rec not in entries:
                        entries.append(rec)
    sites = (
        k.onions
        + k.plates
        + k.goals
        + k.pots
        + tuple(dict.fromkeys(c for c, h, f, g in entries))
    )
    cost = len(k.floor) + sum(sum(d == 1 for d in k.dist[c].values()) for c in sites)
    if cost > 64 and limit > 0:
        return market(k, limit - 1, slack)
    return tuple(entries)


def rate(k):
    o, b, g = k.onions[0], k.plates[0], k.goals[0]
    costs = []
    for p in k.pots:
        a = k.link[o, p]
        r = (a * 5 + k.link[p, b] + k.link[b, p] + k.link[p, g] + k.link[g, o]) / 2.0
        costs.append(r)
    return min(46.0, max(17.0, min(costs), 0.78 * min(costs) + 0.22 * max(costs)))


def bias(z):
    x, m, a, b, v, w, s = z
    q = INV[a] + INV[b] + POT[v] + POT[w] + (INV[abs(s) % 10] + 1 if s else 0)
    if v <= 20:
        q += 0.09 * (10 - v)
    if w <= 20:
        q += 0.09 * (10 - w)
    if s:
        q -= 1.3
    if a % 10 == 5 and min(v, w) > 20:
        q -= 1.5
    if b % 10 == 5 and min(v, w) > 20:
        q -= 1.5
    return q


class Shift(Motion):
    def __init__(self, k, arms, lag=1, mode=0):
        super().__init__(k, tuple(dict.fromkeys(c for c, h, f, g in arms)))
        # The low bits permit a second interaction in the same tick.
        # The high bits describe possible peer poses after its movement.
        self.fmask = (1 << self.n) - 1
        self.lag = lag
        self.mode = mode
        self.gap = 4
        self.stash = {
            h: tuple(
                (self.ix[f], 0, 1, 0, (self.ix[g] + 1) * 10 + h)
                for c, item, f, g in arms
                if h == item
            )
            for h in (3, 5, 9)
        }
        self.job_cache = {}
        self.after_cache = {}

    def translate(self, z):
        return (
            self.ix[z[0]],
            1 << (self.n + self.ix[z[1]]),
            z[2],
            z[3],
            clock(z[4][0]),
            clock(z[4][1]),
            0,
        )

    def after(self, x, M, y, delay):
        key = (x, M, y, delay)
        cached = self.after_cache.get(key)
        if cached is not None:
            return cached
        if len(self.after_cache) >= 64000:
            self.after_cache.clear()

        row = self.addr(x, M)[y]
        data = row[1]
        dt = max(row[0], delay - 1)
        pre = data[min(self.limit, dt)]
        if not pre:
            return ()
        face = y % self.n
        post = self.shift(face, pre)
        out = [(dt + 1, (post << self.n) | (pre & self.fmask))]
        for s in range(dt + 1, min(dt + 1 + self.lag, self.limit + 1)):
            pre = data[s]
            if pre & ~post:
                post = self.shift(face, pre)
                out.append((s + 1, (post << self.n) | (pre & self.fmask)))
            else:
                post = self.shift(face, post)
        self.after_cache[key] = out
        return out

    def jobs(self, a, b, v, w, s):
        """A passed item adds ten to its code to forbid handing it back.
        The sign of the reservation s records which cook can retrieve it.
        """
        key = (a, b, v, w, s)
        cached = self.job_cache.get(key)
        if cached is not None:
            return cached
        if len(self.job_cache) >= 12000:
            self.job_cache.clear()

        at = self.at
        act = []
        h = a % 10
        if s:
            if s < 0 and a == 1:
                return ((-s // 10 - 1, 0, 10 + (-s) % 10, 0, 0),)
            if not self.mode or (s > 0 and a != 1):
                return ()
            if s > 0 and not self.mode & 1:
                return ()
            if s < 0 and not self.mode & 2:
                return ()
        if h == 1:
            need = max(v - 20, 0) + max(w - 20, 0)
            hot = (v <= 20) + (w <= 20)
            have = (b % 10 == 3) + (abs(s) % 10 == 3)
            plates = (b % 10 == 5) + (abs(s) % 10 == 5)
            if need > have or (hot and have < 1):
                act.extend((y, 0, 3, 0, s) for y in at[0])
            if hot > plates or not plates and min(v, w) <= 21:
                act.extend((y, 0, 5, 0, s) for y in at[1])
        elif h == 3:
            if v > 20:
                act.extend((y, 0, 1, 1, s) for y in at[3])
            if w > 20:
                act.extend((y, 0, 1, 2, s) for y in at[4])
        elif h == 5:
            if v <= 20:
                act.extend((y, v, 9, 1, s) for y in at[3])
            if w <= 20:
                act.extend((y, w, 9, 2, s) for y in at[4])
        else:
            act.extend((y, 0, 1, 3, s) for y in at[2])
        if (
            not s
            and h == a
            and h != 1
            and (b == 1 or self.mode & 2 and b % 10 in (3, 9))
        ):
            act.extend(self.stash[h])
        self.job_cache[key] = act
        return act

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
                if g:
                    if s or other != 1:
                        limit = peer + 1
                    else:
                        limit = peer + gap + 2
                if rest > limit or reach[y + flag][0] >= limit:
                    continue
                for d, out in self.after(x, mask, y + flag, rest):
                    if d > limit:
                        break
                    m = incident(v, d) if V < 0 else V
                    r = incident(w, d) if W < 0 else W
                    yield (y, out, new, other, m, r, g), d, reward, flip

    def reconstruct(self, seq):
        """Choose compatible motion endpoints backward along the chosen schedule."""
        if not seq:
            return ()
        out = []
        z = seq[-1][0]
        peer = next(bits(z[1] >> self.n))
        same = False
        for z, prev, d, fl in reversed(seq):
            if not d:
                assert not same and fl
                same = True
                peer = z[0]
                continue
            target = z[0] + self.n * fl
            mask = prev[1] >> self.n
            peer, moves = self.extract(prev[0], mask, target, d, peer, same)
            out.append((moves, fl ^ same))
            same = False
        assert not same
        role = 0
        path = []
        for moves, swap in reversed(out):
            path.extend(((q, p) for p, q in moves) if role else moves)
            role ^= swap
        return tuple(path)


def room(k, arms):
    sites = (
        k.onions
        + k.plates
        + k.goals
        + k.pots
        + tuple(dict.fromkeys(c for c, h, f, g in arms))
    )
    return (
        64 - len(k.floor) - sum(sum(d == 1 for d in k.dist[c].values()) for c in sites)
    )


def staging(k, arms, keep=1, items=(3, 5, 9), slack=4):
    shelves = set(c for c, h, f, g in arms)
    remain = room(k, arms)
    stash = []
    for h in items:
        source = k.goals[0] if h == 9 else k.onions[0] if h == 3 else k.plates[0]
        for p in k.pots:
            rank = []
            for c in k.counters:
                n = sum(d == 1 for d in k.dist[c].values())
                if c not in shelves and n > remain:
                    continue
                for pose, d in k.dist[c].items():
                    if d != 1:
                        continue
                    travel = k.dist[p][pose]
                    deposit = k.dist[source][pose]
                    cost = deposit + travel - k.link[source, p]
                    if travel > 6 or deposit < 2 or cost > slack:
                        continue
                    q = (
                        0.6 * travel
                        + 0.60 * cost
                        + 0.12 * abs(travel - deposit)
                        + 0.2 * (c not in shelves)
                    )
                    rank.append((q, c, h, pose))
            for _, c, h, face in sorted(rank)[:keep]:
                if (c, h, face, face) in stash:
                    continue
                n = sum(d == 1 for d in k.dist[c].values())
                if c not in shelves:
                    if n > remain:
                        continue
                    remain -= n
                    shelves.add(c)
                stash.append((c, h, face, face))
    return tuple(stash)


class Store(Shift):
    def __init__(self, k, arms, stash, lag=1, allow=0, gap=4):
        super().__init__(k, arms + stash, lag, 3)
        self.gap = gap
        self.stored_cache = {}
        self.local = {
            h: tuple(
                (self.ix[f], 0, 1, 0, (self.ix[g] + 1) * 10 + h + 10000)
                for c, item, f, g in stash
                if h == item
            )
            for h in (3, 5, 9)
        }
        self.stash = {
            h: tuple(
                (self.ix[f], 0, 1, 0, (self.ix[g] + 1) * 10 + h)
                for c, item, f, g in arms
                if h == item
            )
            for h in (3, 5, 9)
        }
        self.allow = allow

    def jobs(self, a, b, v, w, s):
        key = (a, b, v, w, s)
        val = self.stored_cache.get(key)
        if val is None:
            if len(self.stored_cache) > 16000:
                self.stored_cache.clear()
            val = self.stored_cache[key] = self.reserve(a, b, v, w, s)
        return val

    def reserve(self, a, b, v, w, s):
        if not s:
            out = super().jobs(a, b, v, w, s)
            if a not in (3, 5, 9) or not self.local[a]:
                return out
            if a == 3:
                if min(v, w) > 20:
                    return out
                if (
                    self.allow == 0
                    and max(v, w) > 20
                    and (max(v, w) != 21 or b % 10 != 3)
                ):
                    return out
                if self.allow == 1 and max(v, w) > 21:
                    return out
                if min(v, w) < 3 and max(v, w) < 5:
                    return out
            elif a == 5:
                if min(v, w) > 20 or min(v, w) < 3:
                    return out
                if self.allow == 0 and max(v, w) > 20:
                    return out
            else:
                if self.allow == 0 and min(v, w) > 20:
                    return out
            return out + list(self.local[a])
        if abs(s) < 10000:
            return super().jobs(a, b, v, w, s)
        held = abs(s) % 10
        pick = (abs(s) - 10000) // 10 - 1
        out = [
            (p, d, u, i, s) for p, d, u, i, x in super().jobs(a, b, v, w, 0) if not x
        ]
        if a == 1:
            if held == 3:
                if max(v, w) > 20 or b % 10 == 5:
                    out.append((pick, 0, 13, 0, 0))
                if max(v, w) <= 21 and b % 10 in (3, 5):
                    out = [e for e in out if e[2] != 3]
            elif held == 5:
                if min(v, w) <= 20:
                    out.append((pick, 0, 15, 0, 0))
                if max(v, w) > 20 or b % 10 == 5:
                    out = [e for e in out if e[2] != 5]
            else:
                out.append((pick, 0, 19, 0, 0))
        return out


def solve(states, edges, ptr, cap=31):
    """Minimize completion time for each remaining order count and physical role.

    Picking, passing and filling all increase the potential. Only a delivery
    can decrease it, and that edge uses the preceding order-count layer.
    """
    n = len(states)
    q = np.asarray([progress(z) for z in states], dtype=np.int32)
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


class Layout:
    """The partial graph and cost table depend only on stationary map geometry."""

    CAP = 90000

    def __init__(self, k, extra=None):
        self.k = k
        self.beta = rate(k) * 1.12
        if extra is not None:
            arms, stash = extra
            self.CAP = 100000
            self.net = c = Store(k, arms, stash, 2)
        else:
            arms = market(k, 3)
            self.net = c = Shift(k, arms, 2, 3)
        self.states = []
        self.index = {}
        self.offer = []
        self.order = array("i")
        self.queue = []
        self.pending = array("I")
        self.ptr = []
        self.eta = None
        # Begin at an onion pickup with an arbitrary second cook. Arrival
        # masks for the actual episode will be derived separately at adoption.
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x] != c.cell[p]:
                    z = (x, 1 << (p + c.n), 3, 1, 23, 23, 0)
                    self.index[z] = len(self.offer)
                    self.offer.append(-1e6)
                    self.order.append(-1)
                    heappush(self.queue, (-1e6, 0, 0, z))

    def advance(self, limit):
        if self.eta is not None or self.queue is None:
            return
        limit = min(limit, self.CAP)
        offer, queue, states = self.offer, self.queue, self.states
        index, pending, ptr = self.index, self.pending, self.ptr
        order = self.order
        beta = self.beta
        edges = self.net.edges
        send = pending.append
        # Intern each discovered state once, regardless of how many incoming
        # edges refer to it. The heap still breaks every tie by the state itself.
        while queue and len(states) < limit:
            _, t, n, z = heappop(queue)
            parent = index[z]
            if order[parent] >= 0:
                continue
            order[parent] = len(states)
            states.append(z)
            ptr.append(len(pending))
            used = set()
            for child, d, r, flip in edges(z):
                if child in used:
                    continue
                used.add(child)
                j = index.get(child)
                if j is None:
                    j = index[child] = len(offer)
                    offer.append(1e6)
                    order.append(-1)
                if order[j] < 0:
                    tt, nn = t + d, n + r
                    rank = tt - beta * (nn + bias(child) / 27)
                    if rank < offer[j]:
                        offer[j] = rank
                        heappush(queue, (rank, tt, nn, child))
                send((j << 8) + (r << 7) + (flip << 6) + d)

    def connect(self):
        if self.queue is None:
            return
        self.advance(self.CAP)
        self.offer = self.queue = None
        self.ptr.append(len(self.pending))
        n = len(self.states)
        # Map provisional identifiers to the actual extraction order. Preserve
        # edge order when pruning states outside the final planning budget.
        order = np.frombuffer(self.order, dtype=np.int32)
        items = np.frombuffer(self.pending, dtype=np.uint32)
        targets = order[items >> 8]
        live = targets >= 0
        src = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.ptr))[live]
        items = items[live]
        count = np.bincount(src, minlength=n).astype(np.int32)
        dead = count == 0
        count[dead] = 1
        ptr = np.cumsum(count, dtype=np.int32) - count
        rows = np.empty((int(count.sum()), 5), dtype=np.int32)
        active = np.ones(len(rows), dtype=np.bool_)
        active[ptr[dead]] = False
        rows[active, 0] = src
        rows[active, 1] = targets[live]
        rows[active, 2] = (items >> 7) & 1
        rows[active, 3] = items & 63
        rows[active, 4] = (items >> 6) & 1
        if np.any(dead):
            ids = np.flatnonzero(dead)
            rows[ptr[dead]] = np.array([0, 0, 0, 900, 0], dtype=np.int32)
            rows[ptr[dead], 0] = rows[ptr[dead], 1] = ids
        self.index = {z: i for i, z in enumerate(self.states)}
        self.pending = self.order = None
        self.ptr = ptr
        self.edges = rows

    def finish(self):
        if self.eta is None:
            self.connect()
            self.eta, self.policy = solve(self.states, self.edges, self.ptr)
            self.ptr = None

    def bridge(self, z, old, h, best, cap=440, window=52, full=True):
        """Connect this episode's actual position to a better continuation."""
        k = self.k
        c = self.net
        goal = best + 1
        answer = None
        pile = []
        memo = {}
        eta = self.eta

        def add(state, t, n, r, back, prefix):
            nonlocal answer, goal
            if t > h:
                return
            key = state, r, n
            if t >= memo.get(key, 999):
                return
            memo[key] = t
            i = self.index.get(state)
            if i is not None:
                x = goal - n
                if 0 < x < len(eta) and eta[x, i, r] <= h - t:
                    count = x
                    while count + 1 < len(eta) and eta[count + 1, i, r] <= h - t:
                        count += 1
                    answer = i, r, count, back, prefix
                    goal = n + count + 1
                if eta[min(3, len(eta) - 1), i, r] < 450:
                    return
            if t < 110 and t < h - 15:
                score = t - self.beta * 0.92 * (n + bias(state) / 27)
                heappush(pile, (score, t, len(memo), n, r, state, back, prefix))

        w = z
        n = 0
        for t, ab in enumerate(old[: window + 1]):
            if not w[5] and (t == 0 or 5 in old[t - 1] or (not pile and not memo)):
                add(c.translate(w), t, n, 0, None, t)
            w, d = step(k, w, *ab)
            n += d
        for _ in range(cap):
            if not pile or (answer and not full):
                break
            _, t, _, n, role, prev, back, prefix = heappop(pile)
            if t > memo[prev, role, n]:
                continue
            for child, d, orders, flip in c.edges(prev):
                if not d and role:
                    continue
                add(
                    child,
                    t + d,
                    n + orders,
                    role ^ flip,
                    ((child, prev, d, flip), back),
                    prefix,
                )
        if not answer:
            return best, ()
        i, r, count, back, prefix = answer
        seq = []
        while back:
            row, back = back
            seq.append(row)
        seq.reverse()
        while count > 0 and len(seq) <= h * 2:
            p = self.policy[count, i, r]
            if p < 0:
                return best, ()
            _, j, x, d, f = self.edges[p].tolist()
            if d > h or (not d and r):
                return best, ()
            seq.append((self.states[j], self.states[i], d, f))
            count -= x
            r ^= f
            i = j
        if count > 0:
            return best, ()
        result = old[:prefix] + c.reconstruct(seq)
        return goal - 1, result


@lru_cache(1)
def layout(k):
    # Leave unrelated layouts on their existing planners.
    sites = k.onions + k.plates + k.goals + k.pots
    if len(k.floor) + sum(d == 1 for p in sites for d in k.dist[p].values()) > 64:
        return None
    return Layout(k)


def improve(plan, z, old, h, option):
    # Reproduce the ordinary controller's fallback before accepting a change.
    best = realized(plan.k, z, old, h, option)
    value, path = plan.bridge(z, old, h, best)
    if not path or len(path) > h or value <= best:
        return old
    served = 0
    for a, b in path:
        z, n = step(plan.k, z, a, b)
        served += n
    return path if served > best else old


@lru_cache(1)
def second_layout(k):
    # Include a nearby buffer for simmering pots. At most one serving,
    # ingredient or plate can be awaiting a second visit in this search.
    arms = market(k, 2)
    extras = staging(k, arms)
    return Layout(k, (arms, extras)) if extras else None


# Consume suffix updates in the incumbent's original chronological order.
# During a match these predictions use only this cook pair's joint state.
FORECAST = {2: 3, 3: 5, 4: 7, 5: 9, 6: 11, 7: 13, 8: 15, 9: 17, 10: 19, 11: 21, 12: 24}
EARLY = {
    2: 2500,
    3: 9500,
    4: 18500,
    5: 27500,
    6: 34000,
    7: 43000,
    8: 53000,
    9: 67000,
    10: 79000,
    11: -1,
}
LATE = {
    13: 7000,
    14: 22000,
    15: 39000,
    16: 56000,
    17: 74000,
    18: 90000,
    19: -1,
}


def warm(plan, upto):
    if upto == -1:
        plan.connect()
    else:
        plan.advance(upto)


class Team(Prior):
    def pair(self, obs):
        t = obs["step"]
        if t == 2:
            actual = super().pair(obs)
            if (
                self.k is None
                or self.start != 0
                or not eligible(self.k)
                or len(self.actions) <= 24
                or layout(self.k) is None
            ):
                return actual
            self.future = (3, step(self.k, encode(self.k, obs), *actual)[0])
        if t > 24 or t < 2 or not getattr(self, "future", None):
            return super().pair(obs)
        if t in FORECAST:
            u, state = self.future
            while u <= FORECAST[t] and u < len(self.actions):
                if u % 2 or u == 24:
                    super().pair(decode(self.k, state, u))
                if u >= len(self.actions):
                    break
                state = step(self.k, state, *self.actions[u])[0]
                u += 1
            self.future = u, state
            if t in (3, 4, 5, 7):
                from work13 import area
                if area(self.k) in (1, 3):
                    from replan14 import exit_search
                    exit_search(self.k, 4, 14400).advance(min(t - 2, 4))
            plan = layout(self.k)
            if t in EARLY:
                warm(plan, EARLY[t])
            elif u > 24:
                plan.finish()
                new = improve(
                    plan, encode(self.k, obs), self.actions[t:], 400 - t, self.option
                )
                self.actions = self.actions[:t] + new
        elif t <= 20 and t < len(self.actions):
            plan = second_layout(self.k)
            if plan is not None:
                if t in LATE:
                    warm(plan, LATE[t])
                elif t == 20:
                    plan.finish()
                    new = improve(
                        plan,
                        encode(self.k, obs),
                        self.actions[t:],
                        400 - t,
                        self.option,
                    )
                    self.actions = self.actions[:t] + new
        if t < len(self.actions):
            return list(self.actions[t])
        return self.backup.pair(obs)
