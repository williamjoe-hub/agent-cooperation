"""Partner-conditioned event graph and inventory-aware routing on unfamiliar layouts."""

import numpy as np
from functools import lru_cache
from dynamics import encode, step, advance17
from cross import intend, predict, Cross, transfer
from work13 import area, enact


class Layout:
    def __init__(self, k):
        self.floor = sum(1 << x for x in k.floor)
        self.faces = {
            c: tuple((x, 1 << (x // 4)) for x, a in k.first[c].items() if a == 5)
            for c in k.first
        }
        self.back = {
            x: tuple(
                (1 << (y // 4), y // 4, a ^ 1)
                for a, y in enumerate(k.moves[4 * x][:4])
                if y // 4 != x
            )
            for x in k.floor
        }
        self.passable = {}
        for value, src, tgt in [
            (3, k.onions, k.pots),
            (5, k.plates, k.pots),
            (9, k.pots, k.goals),
        ]:
            gain = {}
            for c in k.counters:
                if len(self.faces[c]) < 2:
                    continue
                for p in src:
                    for q in tgt:
                        benefit = k.link[p, q] - k.link[p, c] - k.link[c, q]
                        if benefit > 0:
                            gain[c] = max(gain.get(c, 0), benefit)
            self.passable[value] = tuple(sorted(gain, key=lambda c: -gain[c]))
        self.service = {p: min(k.link[p, g] for g in k.goals) for p in k.pots}
        self.work = {p: min(k.link[p, o] + k.link[o, p] for o in k.onions) for p in k.pots}
        self.mean = min(
            44,
            max(
                17,
                min(
                    0.5
                    * (
                        3 * self.work[p]
                        + self.service[p]
                        + min(k.link[b, p] for b in k.plates)
                        + min(k.link[g, o] for g in k.goals for o in k.onions)
                    )
                    for p in k.pots
                ),
            ),
        )


layout = lru_cache(24)(Layout)


@lru_cache(32768)
def partner(k, q, v, h, t, it, sty):
    """Advance the partner alone. The caller handles occupancy and simultaneous work."""
    a = intend(k, q, v, h, t, it, sty)
    if a < 0:
        a = 4
    if a != 5:
        return a, k.moves[q][a], v, advance17(t), it, 0
    z, r = step(k, (q, q, v, h, t, it), 5, 4)
    return a, z[0], z[2], z[4], z[5], r


def path(grid, hist, f):
    """Backtrack one feasible trajectory, including the final turn to face the station."""
    if not hist:
        return (5,)
    moves = [5, f % 4]
    x = f // 4
    for bits in reversed(hist[:-1]):
        if bits & (1 << x):
            moves.append(4)
            continue
        for mask, y, a in grid.back[x]:
            if mask & bits:
                moves.append(a)
                x = y
                break
        else:
            moves.append(4)
    return tuple(reversed(moves))


@lru_cache(8192)
def handoffs(k, s, h):
    d = k.dist
    grid = layout(k)
    end = k.goals if h == 9 else k.pots
    near = lambda c: d[c][s] + min(k.link[c, t] for t in end)
    return tuple(sorted(grid.passable[h], key=near)[:2])


def targets(k, s, h, v, ts, it):
    mn, mx = min(ts), max(ts)
    if h == 1:
        sites = k.onions
        if mn <= 20 or mn == 21 and v == 3:
            sites += k.plates
        if it:
            sites += tuple(c for c, w in it if w != 5 or mn <= 21)
        return sites
    if h == 9:
        sites = k.goals
    elif h == 3:
        sites = tuple(p for p, t in zip(k.pots, ts) if t > 20 or t <= 10 and v in (1, 5))
    else:
        sites = tuple(p for p, t in zip(k.pots, ts) if t <= 20 or t == 21 and v == 3)
    if len(it) < 2:
        for c in handoffs(k, s, h):
            if c not in dict(it):
                sites += (c,)
    if (
        not sites
        or h in (3, 5)
        and (h == 3 and mn <= 20 and mx <= 21 and v == 3 or h == 5 and v == 5)
    ):
        c = min(
            (c for c in k.counters if c not in dict(it)),
            key=lambda c: k.dist[c][s],
            default=None,
        )
        if c is not None:
            sites += (c,)
    return sites


@lru_cache(24576)
def expand(k, i, z, style):
    """Advance a bitset of reachable cells against the other cook’s predicted path.

    Return each earliest successful interaction by approach face. Include direct
    detours as alternatives when they change the resulting state or item flow.
    """
    j = 1 - i
    s, q, h, v, ts, it = z[i], z[j], z[i + 2], z[2 + j], z[4], z[5]
    geo = layout(k)
    sites = targets(k, s, h, v, ts, it)
    legacy = Cross.options17(k, i, True, z)
    sites += tuple(c for c in legacy if c not in sites)
    # Avoid an immediate reversal of the previous counter interaction.
    face = s // 4 + (-k.w, k.w, 1, -1)[s % 4]
    if face in k.counters and len(sites) > 1:
        sites = tuple(c for c in sites if c != face)

    cand = [(c, f, b) for c in sites for f, b in geo.faces[c]]
    if not cand:
        return ()
    limit = max(k.dist[c][s] for c in sites) + 4
    if h == 5:
        limit = max(limit, min(24, min(ts) + 5))
    if h == 3 and max(ts) <= 20:
        limit = max(limit, min(24, min(ts) + 4))
    limit = min(limit, 26)
    previous = 0
    bits = 1 << (s // 4)
    hist = []
    earned = 0
    w = k.w
    out = []
    delay = 0
    for tick in range(limit):
        a, qn, vn, tn, inn, r = partner(k, q, v, h, ts, it, style)
        nextcell = 1 << (qn // 4)
        live = bits & ~nextcell
        if not live:
            a = 4
            qn = q
            vn = v
            tn = advance17(ts)
            inn = it
            r = 0
            delay += 1
            nextcell = 1 << (qn // 4)
            live = bits
        faceable = previous & bits
        if tick == 0 or faceable:
            for target in cand[:]:
                c, f, b = target
                if not (faceable & b or not tick and s == f):
                    continue
                if b & nextcell:
                    if qn // 4 == q // 4:
                        continue
                    act = 4
                else:
                    act = a
                base = (q, f, v, h, ts, it) if i else (f, q, h, v, ts, it)
                end, r0 = step(k, base, *((act, 5) if i else (5, act)))
                if end[2 + i] != h:
                    moves = path(geo, hist, f)
                    out.append((end, earned + r0, moves, delay + (act != a)))
                    cand.remove(target)
                elif c not in k.pots or h == 3 and ts[k.pots.index(c)] > 10:
                    cand.remove(target)
        if not cand:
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
    if sites:
        used = {x[0] for x in out}
        for c in sites:
            end, n, leg, hits = Cross.expansion(k, i, style, True, z, c, 22)
            if end[2 + i] == h or end in used:
                continue
            out.append((end, n, tuple(a for _, a in leg), 0))
    return tuple(out)


POT = tuple(0.56 + 0.008 * (20 - j) for j in range(21)) + (0.36, 0.18, 0.0)
HAND = {1: 0.0, 3: 0.08, 5: 0.052, 9: 0.84}


@lru_cache(16384)
def merit(z):
    return (
        POT[z[4][0]]
        + POT[z[4][1]]
        + HAND[z[2]]
        + HAND[z[3]]
        + sum(0.64 if h == 9 else 0.024 for c, h in z[5])
    )


@lru_cache(65536)
def stock_value(k, z):
    s, q, h, v, ts, it = z
    d = k.dist
    pots = [(p, t) for p, t in zip(k.pots, ts) if t > 20]
    loaded = [(p, t) for p, t in zip(k.pots, ts) if t <= 20]
    geo = layout(k)
    total = 0.0
    for p, t in pots:
        total += 0.19 * (23 - t)
    for p, t in loaded:
        total += 0.60 - 0.005 * t + max(0.0, 0.17 - 0.01 * geo.service[p])
    for x, w in ((s, h), (q, v)):
        if w == 9:
            total += 0.96 - 0.013 * min(d[g][x] for g in k.goals)
        elif w == 3:
            dest = min((d[p][x] for p, t in pots), default=9)
            total += max(0.02, 0.163 - 0.012 * dest)
        elif w == 5:
            dest = min((max(d[p][x], t + 1) for p, t in loaded), default=18)
            total += max(0.0, 0.134 - 0.009 * dest)
        else:
            dt = min(d[o][x] for o in k.onions)
            if loaded:
                dt = min(dt, min(d[o][x] for o in k.plates))
            total += max(0.0, 0.064 - 0.008 * dt)
    for c, w in it:
        if w == 9:
            total += 0.74
        elif w == 3:
            dist = min((k.link[c, p] for p, t in pots), default=7)
            reach = min(d[c][s], d[c][q])
            total += max(0.0, 0.128 - 0.009 * (dist + 0.5 * reach))
        elif w == 5:
            total += 0.025
    return total


def opening(k, i):
    o = k.onions[0]
    start = min(x for x, d in k.dist[o].items() if d == 1)
    seeds = []
    for a, q in enumerate(k.moves[start][:4]):
        if q // 4 == start // 4:
            continue
        q = q // 4 * 4 + (a ^ 1)
        seeds.append((start, q, 3, 1, (23, 23), ()))
        seeds.append((q, start, 1, 3, (23, 23), ()))
    return seeds


@lru_cache(6)
def closure(k, i, sty, cap, store):
    """Construct the bounded recurring work graph from a common loading position.

    For each order count, propagate remaining service time along edges. An edge
    that delivers one or two soups uses an already computed smaller count.
    """
    states = opening(k, i)
    lookup = {z: n for n, z in enumerate(states)}
    arcs = []
    ptr = []
    for n, z in enumerate(states):
        ptr.append(len(arcs))
        for child, r, seq, d in expand(k, i, z, sty):
            if len(child[5]) > store:
                continue
            t = lookup.get(child)
            if t is None:
                if len(states) >= cap:
                    continue
                t = lookup[child] = len(states)
                states.append(child)
            arcs.append((n, t, r, len(seq), seq))
        if len(arcs) == ptr[-1]:
            arcs.append((n, n, 0, 2000, ()))
    if not arcs:
        return None
    src, dst, rew, cost = np.asarray([a[:4] for a in arcs], dtype="i").T
    idx = np.arange(len(arcs), dtype="i")
    ptr = np.asarray(ptr, dtype="i")
    served = rew > 0
    target = dst[served]
    two = rew[served] > 1
    length = len(states)
    times = [np.zeros(length, dtype="i")]
    policy = [None]
    for level in range(1, 31):
        eta = np.full(length, 9000, dtype="i")
        exact = times[-1][target]
        if level > 1:
            exact[two] = times[-2][target[two]]
        for _ in range(25):
            candidate = eta[dst]
            candidate[served] = exact
            candidate += cost
            better = np.minimum.reduceat(candidate, ptr)
            if not (better < eta).any():
                break
            eta = np.minimum(eta, better)
        if eta.min() > 405:
            break
        times.append(eta)
        policy.append(
            np.minimum.reduceat(np.where(candidate == eta[src], idx, len(arcs)), ptr)
        )
    return lookup, arcs, np.stack(times, axis=1), policy


def read_plan(arcs, policy, root, n, steps):
    out = []
    while n > 0 and len(out) < steps:
        e = policy[n][root]
        if e >= len(arcs):
            return
        _, root, r, _, seq = arcs[e]
        if not seq:
            return
        out.extend(seq)
        n -= r
    return tuple(out)


@lru_cache(4096)
def project(k, i, z, sty, h, cap, store, depth, width):
    """Use a short search to join the observed state to a recurring schedule."""
    table = closure(k, i, sty, cap, store)
    if table is None:
        return ()
    lookup, arcs, times, policy = table
    rate = max(18, layout(k).mean)
    best = -1e9
    solution = None
    seen = {}
    frontier = [(z, 0, (), 0.0)]
    for d in range(depth + 1):
        pool = {}
        for state, n, prefix, bonus in frontier:
            t = len(prefix)
            if t > h:
                continue
            idx = lookup.get(state)
            if idx is not None:
                tt = times[idx]
                rem = h - t
                have = int(tt.searchsorted(rem, side="right")) - 1
                if have > 0:
                    done = int(tt[have])
                    gap = int(tt[have + 1] - done) if have + 1 < len(tt) else rate
                    value = (
                        n
                        + have
                        + min(0.96, (rem - done) / max(8, 0.25 * rate + 0.75 * gap))
                    )
                    value += 0.0009 * bonus - 0.00015 * (t + done)
                    if value > best:
                        best = value
                        solution = prefix, idx, have
            if d >= depth or t >= 110:
                continue
            current = merit(state)
            for end, r, moves, delay in expand(k, i, state, sty):
                newt = t + len(moves)
                if seen.get((end, n + r), 999) <= newt:
                    continue
                seen[(end, n + r)] = newt
                val = merit(end)
                change = bonus + (80 - newt) * (r + val - current)
                score = n + r + val + 0.001 * change - newt / rate
                if end not in pool or score > pool[end][0]:
                    pool[end] = score, (end, n + r, prefix + moves, change)
        if not pool:
            break
        frontier = [
            pair for score, pair in sorted(pool.values(), key=lambda x: -x[0])[:width]
        ]
    if solution:
        prefix, idx, n = solution
        if len(prefix) >= 42:
            return prefix[:42]
        tail = read_plan(arcs, policy, idx, n, 42 - len(prefix))
        if tail:
            return (prefix + tail)[:42]
    return ()


@lru_cache(1536)
def search(k, i, z, sty, left, relay):
    """Plan over successive interactions, retaining alternatives at each arrival time."""
    cap, pref, delay_cost = (121, 0.0025, 0.005) if relay else (96, 0.0035, 0.008)
    horizon = min(cap, left)
    cost = (1.0 if relay else 0.86) / layout(k).mean
    grid = [{} for _ in range(horizon + 1)]
    grid[0][z] = (0.0, 0, (), 0.0)
    best = -1e9
    chosen = ()
    success = (0, -1000)
    seen = {}
    for d, bucket in enumerate(grid):
        if not bucket:
            continue
        for state, (_, count, old, bonus) in sorted(bucket.items(), key=lambda p: -p[1][0])[
            :11
        ]:
            prev_time = seen.get((state, count), 999)
            if prev_time < len(old) or relay and prev_time == len(old):
                continue
            seen[state, count] = len(old)
            val = stock_value(k, state) if relay else merit(state)
            for end, n, seq, delay in expand(k, i, state, sty):
                t = len(old) + len(seq)
                total = n + count
                if seen.get((end, total), 999) <= t:
                    continue
                if not relay and t > horizon + 20:
                    continue
                if t <= left and n and (total, -t) > success:
                    success = (total, -t)
                    if horizon == left:
                        chosen = old + seq
                value = stock_value(k, end) if relay else merit(end)
                adv = bonus + pref * (horizon - t) * (n + value - val) - delay_cost * delay
                score = total + value + adv - t * cost
                if t >= horizon:
                    if horizon == left and success[0]:
                        continue
                    if score > best:
                        best = score
                        chosen = old + seq
                    continue
                idx = max(d + 1, t // 5)
                if idx >= len(grid):
                    continue
                dest = grid[idx]
                if end not in dest or dest[end][0] < score:
                    dest[end] = score, total, old + seq, adv
        grid[d] = None
    return chosen


@lru_cache(64)
def kind(k):
    family = area(k)
    if family < 0 or len(k.onions) != 1 or len(k.plates) != 1 or len(k.goals) != 1:
        return 0
    # On a divided room, account for items in transit over the wall. The old
    # planner already handles bottleneck handoffs and short loops efficiently.
    if transfer(k):
        return 2 if family == 3 else 0
    if k.ring and max(layout(k).work.values()) <= 8:
        return 0
    return 1


class History:
    """This state belongs to exactly one episode."""

    def __init__(self):
        self.old = None
        self.a = 4
        self.n = 0
        self.err = [0, 0, 0]
        self.active = False
        self.route = []
        self.style = 0
        self.revisit = {}
        self.events = 0
        self.short = 0.0
        self.until = 0

    def see(self, k, z, i, relay):
        old = self.old
        self.old = z
        if old is None:
            return
        self.n += 1
        j = 1 - i
        same = False
        for m in range(3):
            b = predict(k, old, j, m)
            v, _ = step(k, old, *((b, self.a) if i else (self.a, b)))
            self.err[m] += int(v != z)
            same |= v == z
        self.short = 0.90 * self.short + int(not same)
        if min(self.err) < self.err[self.style]:
            self.style = self.err.index(min(self.err))
            if not relay:
                self.route.clear()
        if old[2 + j] != z[2 + j]:
            self.events += 1
        if relay and self.n >= 10:
            if not self.active and min(self.err) <= 0.09 * self.n:
                self.active = True
            elif self.active and min(self.err) > 0.155 * self.n:
                self.active = False
        elif not relay and self.n >= 15:
            if (
                not self.active
                and self.events
                and min(self.err) <= 0.09 * self.n
                and self.short < 1.2
            ):
                self.active = True
            if self.active and (min(self.err) > 0.145 * self.n or self.short > 2.5):
                self.active = False
        if old[4] != z[4]:
            self.revisit.clear()
        self.revisit[z] = 1 + self.revisit.get(z, 0)

    def plan(self, k, z, i, h, relay):
        if not self.active or self.n < 12 or self.revisit[z] >= 3 or self.n < self.until:
            self.route.clear()
            return
        if self.route and self.route[-1][0] != z:
            self.route.clear()
        if not self.route:
            seq = ()
            if not relay and h > 80:
                seq = project(k, i, z, self.style, h, 1850, 0, 7, 8)
            if not seq:
                seq = search(k, i, z, self.style, min(122 if relay else 97, h), relay)
            if not seq:
                if not relay:
                    self.until = self.n + 4
                return
            v = z
            for a in seq[: 24 if relay else 32]:
                self.route.append((v, a))
                b = predict(k, v, 1 - i, self.style)
                v, _ = step(k, v, *((b, a) if i else (a, b)))
            self.route.reverse()
        return self.route.pop()[1]


def attempt(k, z, i, r, h):
    mode = kind(k)
    if not mode:
        return
    relay = mode == 2
    r.see(k, z, i, relay)
    return r.plan(k, z, i, h, relay)


def choose(e, obs, old):
    if not kind(e.k):
        return old(e, obs)
    if not hasattr(e, "freight24"):
        e.freight24 = History()
    r = e.freight24
    z = encode(e.k, obs)
    a = attempt(e.k, z, e.role, r, obs["remaining"])
    if a is None:
        r.a = old(e, obs)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
