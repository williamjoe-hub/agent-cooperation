"""Team service forecasts and a finite-horizon graph of reachable interaction poses.

At each decision, score the first task under several forecasts of teammate pace
and plate timing. Planner memoization contains deterministic state transitions,
not episode histories. Geometry keys are immutable kitchens.
"""

from functools import lru_cache
from operator import itemgetter
from dynamics import advance17, step
from weather25 import Log
from freight24 import layout, path
from district25 import speed


@lru_cache(8192)
def closest(k, q, it):
    busy = dict(it)
    return min((c for c in k.counters if c not in busy), key=lambda c: k.dist[c][q], default=None)


@lru_cache(32768)
def task(k, q, v, h, ts, it, style):
    """Route to one next interaction. style: loading bias, dish lead,
    use loose stock, assume the partner is blocked, progress fraction."""
    fill, lead, shelf, frozen, pace = style
    if frozen:
        return None
    d = k.dist
    if v == 9:
        return k.goals[0]
    a, b = k.pots
    x, y = ts
    if v == 3:
        if x > 20 or y > 20:
            if y <= 20:
                return a
            if x <= 20:
                return b
            return a if d[a][q] + fill * (x - y) <= d[b][q] else b
        return closest(k, q, it)
    if v == 5:
        if x <= 20 or y <= 20:
            if y > 20:
                return a
            if x > 20:
                return b
            return (
                a
                if max(d[a][q], x + 1) + 0.11 * d[a][q] <= max(d[b][q], y + 1) + 0.11 * d[b][q]
                else b
            )
        return closest(k, q, it)
    o = k.onions[0]
    p = k.plates[0]
    if shelf and it:
        for c, w in it:
            if w == 9:
                return c
            if w == 3 and d[c][q] < d[o][q]:
                o = c
            if w == 5 and d[c][q] < d[p][q]:
                p = c
    if min(ts) > 20:
        return o
    if h == 5 and max(ts) > 20:
        return o
    if max(ts) <= 20:
        return p
    if lead == -2:
        return o
    if lead == -1:
        return p if d[p][q] <= d[o][q] + 6 else o
    if lead == 42:
        burner = a if x < y else b
        return p if min(ts) <= d[p][q] + k.link[p, burner] + 1 else o
    return p if min(ts) <= lead else o


@lru_cache(32768)
def motion(k, q, v, h, ts, it, style):
    c = task(k, q, v, h, ts, it, style)
    if c is None:
        return 4, q, v, advance17(ts), it, 0
    a = k.first[c][q]
    if a != 5:
        return a, k.moves[q][a], v, advance17(ts), it, 0
    z, r = step(k, (q, q, v, h, ts, it), 5, 4)
    return 5, q, z[2], z[4], z[5], r


class Member(Log):
    """Infer pace and loading preferences from only this episode."""

    def __init__(self):
        super().__init__()
        self.fill = self.served = self.plate = self.take = 0
        self.choice = self.lead = self.oppose = self.offer = 0
        self.excess = self.ideal = 0
        self.prefs = [0] * 4
        self.start = None
        self.queue = []
        self.marker = None
        self.target = None
        self.retreat = 0
        self.used = 0
        self.predicting = False

    def learn(self, k, z, i):
        old = self.prev
        self.see(k, z, i)
        j = 1 - i
        q = z[j]
        if old is None:
            self.start = (q, self.t)
            return
        v0, v = old[j + 2], z[j + 2]
        if v0 == v:
            return
        c = q // 4 + (-k.w, k.w, 1, -1)[q % 4]
        if c not in k.dist:
            return
        p0, t0 = self.start
        self.start = q, self.t
        dt = self.t - t0
        best = k.dist[c][p0]
        if v0 != 5 and dt >= best:
            self.ideal += best
            self.excess += min(33, dt - best)
        if c in k.counters:
            self.offer += int(v0 == 1)
        elif v0 == 9:
            self.served += 1
        elif v0 == 3:
            self.fill += 1
            x, y = old[4]
            if x > 20 and y > 20:
                a, b = k.pots
                for m, f in enumerate((0, 2, 5, 12)):
                    cost = k.dist[a][p0] - k.dist[b][p0] + f * (x - y)
                    self.prefs[m] += int((cost > 0 and c == a) or (cost < 0 and c == b))
        elif v0 == 5:
            self.take += int(v == 9)
        elif v0 == 1:
            self.plate += int(v == 5)
            if old[i + 2] != 5 and min(old[4]) <= 20 and max(old[4]) > 20:
                self.choice += 1
                if v == 5:
                    self.lead += min(old[4])
                elif min(old[4]) <= 5:
                    self.oppose += 1

    def beliefs(self):
        fill = (0, 2, 5, 12)[min(range(4), key=lambda n: self.prefs[n] + (0.7, 0.5, 0, 0.4)[n])]
        lead = 42
        if self.oppose >= max(2, self.plate + 1):
            lead = -2
        elif self.plate >= 2:
            if self.lead / self.plate <= 3:
                lead = 5
            elif self.lead / self.plate >= 10:
                lead = 20
            else:
                lead = 10
        pace = (12 + self.ideal) / (14 + self.ideal + self.excess)
        pct = min(10, max(3, round(10 * pace)))
        if self.peer_hand > 14 and self.still > 5 or self.peer_hand >= 24:
            pct = max(2, pct - 4)
        frozen = self.peer_hand > 28 and self.still > 8 or self.peer_hand >= 49
        shelf = self.offer >= 1
        main = fill, lead, shelf, frozen, pct
        if frozen:
            return ((main, 0.75), ((fill, lead, shelf, False, 4), 0.25))
        slow = 0 if fill >= 2 else 5
        low = -2 if lead in (5, -2) or self.oppose else 6
        high = -1 if lead != 20 else 42
        weak = self.still > 7 or self.peer_hand > 23
        return (
            (main, 0.51),
            ((slow, low, shelf, weak, max(3, pct - 2)), 0.27),
            ((fill, high, shelf, False, min(10, pct + 1)), 0.22),
        )

    def available(self):
        n = self.t
        miss = min(self.fail)
        if self.predicting:
            if n >= 25 and miss <= 0.085 * n:
                self.predicting = False
        elif n >= 13 and miss >= max(4, 0.139 * n) and (n >= 30 or self.short >= 1.38):
            self.predicting = True
        return self.predicting


def sites(k, s, h, v, ts, it):
    low, high = min(ts), max(ts)
    if h == 9:
        return k.goals
    if h == 1:
        options = k.onions if high > 20 or v == 5 and low <= 9 else ()
        if low <= 20 and (high <= 20 or v != 5):
            options += k.plates
        for c, w in it:
            if w == 9 or w == 3 and high > 20 or w == 5 and low <= 20:
                options += (c,)
        return options
    if h == 3:
        options = tuple(p for p, t in zip(k.pots, ts) if t > 20 or (v == 5 and t <= 12))
    else:
        options = tuple(p for p, t in zip(k.pots, ts) if t <= 20 or t == 21 and v == 3)
    if not options:
        d = closest(k, s, it)
        if d is not None:
            options += (d,)
    return options


@lru_cache(18432)
def exits(k, z, belief):
    """Bit sets track the free cells reachable after each predicted move."""
    s, q, h, v, ts, it = z
    g = layout(k)
    w = k.w
    targets = []
    opts = sites(k, s, h, v, ts, it)
    if not opts:
        return ()
    for c in opts:
        targets.extend((c, f, mask) for f, mask in g.faces[c])
    limit = max(k.dist[c][s] for c in opts) + 4
    if h == 5:
        limit = max(limit, min(ts) + 3)
    if h == 3 and max(ts) <= 20:
        limit = max(limit, min(ts) + 5)
    limit = min(limit, 26)
    reach = 1 << (s // 4)
    hist = []
    prev = orders = delay = 0
    pct = belief[-1]
    progress = 5
    out = []
    for dt in range(limit):
        progress += pct
        if progress >= 10:
            progress -= 10
            b, y, u, t, a, r = motion(k, q, v, h, ts, it, belief)
        else:
            b, y, u, t, a, r = 4, q, v, advance17(ts), it, 0
        dst = 1 << (y // 4)
        live = reach & ~dst
        if not live:
            b, y, u, t, a, r = 4, q, v, advance17(ts), it, 0
            dst = 1 << (q // 4)
            live = reach
            delay += 1
        ready = prev & reach
        if ready or not dt:
            for target in targets[:]:
                c, f, m = target
                if not (ready & m or not dt and f == s):
                    continue
                if m & dst and y // 4 == q // 4:
                    continue
                if c in k.pots:
                    timer = ts[k.pots.index(c)]
                    if h == 5 and timer > 0 or h == 3 and timer <= 20:
                        continue
                alt = 4 if m & dst else b
                result, r0 = step(k, (f, q, h, v, ts, it), 5, alt)
                if result[2] != h:
                    seq = path(g, hist, f)
                    out.append((c, result, orders + r0, seq, delay + (alt != b)))
                    targets.remove(target)
                elif c not in k.pots:
                    targets.remove(target)
        if not targets:
            break
        hist.append(live)
        prev = live
        reach = (live | live << 1 | live >> 1 | live << w | live >> w) & g.floor & ~dst
        q, v, ts, it = y, u, t, a
        orders += r
    return tuple(out)


@lru_cache(32768)
def value(k, z):
    """Potential of ingredients, current orders and carried inventory."""
    s, q, h, v, ts, it = z
    total = 0.0
    geo = layout(k)
    d = k.dist
    good = 0
    for p, t in zip(k.pots, ts):
        if t > 20:
            total += 0.193 * (23 - t)
        else:
            total += 0.755 - 0.006 * t - 0.009 * geo.service[p]
            good += 1
    for x, a, other in ((s, h, v), (q, v, h)):
        if a == 9:
            total += 0.963 - 0.014 * d[k.goals[0]][x]
        elif a == 3 and max(ts) > 20:
            total += max(0.025, 0.151 - 0.012 * min(d[p][x] for p, t in zip(k.pots, ts) if t > 20))
        elif a == 5 and good:
            total += max(
                0.0, 0.156 - 0.011 * min(max(d[p][x], t + 1) for p, t in zip(k.pots, ts) if t <= 20)
            )
        elif a == 1:
            dist = d[k.onions[0]][x]
            if good and (other != 5 or good > 1):
                dist = min(dist, d[k.plates[0]][x])
            total += max(-0.04, 0.055 - 0.009 * dist)
        else:
            total -= 0.029
    if h == v == 5 and good < 2:
        total -= 0.15
    if h == v == 3 and max(ts) == 21 and min(ts) <= 20:
        total -= 0.1
    for c, a in it:
        if a == 9:
            total += 0.72
        if a == 3:
            total += max(0.0, 0.074 - 0.009 * min(k.link[c, p] for p in k.pots))
    return total


@lru_cache(4096)
def evaluate(k, root, belief, horizon):
    """Bounded beam expansion with a separate root choice for each station."""
    span, width, tick = 36, 3, 5
    final = horizon <= span
    limit = min(horizon, span)
    rate = speed(k)
    price = (0.57 + 0.04 * belief[-1]) / rate
    base = value(k, root)
    pool = [{} for _ in range(limit + 1)]
    pool[0][root] = (0.0, root, 0, 0, 0.0, None, ())
    seen = {}
    best = {}
    options = {}
    for p, bucket in enumerate(pool):
        if not bucket:
            continue
        # Preserve diverse first choices for comparisons near the root.
        chosen = sorted(bucket.values(), key=itemgetter(0), reverse=True)
        cap = width
        for rank, z, t, n, bonus, c0, seq in chosen:
            sig = z, n
            if seen.get(sig, 999) <= t:
                continue
            seen[sig] = t
            arcs = exits(k, z, belief)
            if not arcs:
                continue
            cap -= 1
            val = value(k, z)
            for c, y, gain, actions, wait in arcs:
                dt = t + len(actions)
                count = n + gain
                if seen.get((y, count), 999) <= dt:
                    continue
                next_c = c if not t else c0
                first = actions if not t else seq
                if not t and (c not in options or len(actions) < len(options[c])):
                    options[c] = actions
                after = value(k, y)
                extra = (
                    bonus
                    + 0.007 * (limit - min(dt, limit)) * (gain + after - val)
                    - 0.007 * wait
                    - 0.068 * (c in k.counters and z[2] != 1)
                    - 0.024 * (c in k.counters and z[2] == 1 and y[2] != 9)
                )
                score = count + after - base + extra - price * dt
                if final and dt <= limit and gain:
                    score0 = count + extra - 0.003 * dt
                    if score0 > best.get(next_c, (-99,))[0]:
                        best[next_c] = (score0, first)
                if dt >= limit:
                    if final:
                        score = n + 0.28 * (after - base) + extra - 0.004 * dt - 0.2
                    if score > best.get(next_c, (-99,))[0]:
                        best[next_c] = (score, first)
                    continue
                dest = pool[max(p + 1, dt // tick)]
                if y not in dest or score > dest[y][0]:
                    dest[y] = score, y, dt, count, extra, next_c, first
            if not cap:
                break
    if not best:
        return tuple((c, -0.04 * len(seq), seq) for c, seq in options.items())
    high = max(r[0] for r in best.values())
    return tuple((c, score - high, seq) for c, (score, seq) in best.items())


def plan(k, z, i, r, h):
    root = (z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5])
    span = 36
    choices = {}
    paths = {}
    for belief, p in r.beliefs():
        result = evaluate(k, root, belief, min(h, span + 1))
        for c, d, seq in result:
            choices[c] = choices.get(c, 0.0) + p * max(0.005, 0.30 + d)
            if c not in paths:
                paths[c] = seq
    if choices:
        c = max(choices, key=choices.get)
        return c, paths[c]
    return None, ()


def observed(k, z, i, r, h):
    """Reuse the chosen route while the poses and job type still agree."""
    s, q, w, v, ts, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    if r.queue and r.marker == (w, v, tuple(t <= 20 for t in ts), it):
        p, a = r.queue[-1]
        if p == s and (a >= 4 or k.moves[s][a] // 4 != q // 4 or r.still <= 1):
            if a == 5 and r.target in k.pots and w == 5 and ts[k.pots.index(r.target)] != 0:
                return
            r.queue.pop()
            return a


def attempt(k, z, i, r, h):
    """Commit to one interaction, then reconsider with fresh evidence."""
    if r.retreat:
        r.retreat -= 1
        return
    if r.count >= 4 or r.clash >= 2 or r.dry >= 37:
        r.queue.clear()
        r.retreat = 4
        return
    a = observed(k, z, i, r, h)
    if a is not None:
        return a
    if r.used >= 145 or h < 4:
        return
    r.used += 1
    s, _q, w, v, ts, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    r.queue = []
    c, seq = plan(k, z, i, r, h)
    if not seq:
        r.retreat = 3
        return
    r.target = c
    r.marker = w, v, tuple(t <= 20 for t in ts), it
    for a in seq:
        r.queue.append((s, a))
        s = k.moves[s][a]
    r.queue.reverse()
    return r.queue.pop()[1]
