"""Reorder counter deliveries between cooks in disconnected kitchens.

The supply cook can set down one or two later ingredients before the next
one the serving cook needs. Each side keeps its own clock. Check a proposed
schedule at the actual state before changing any action.
"""

from functools import lru_cache
from itertools import zip_longest
from operator import itemgetter
import numpy as np
from dynamics import encode, step
from handoff8 import walk
from transfer8 import realized
from cadence24 import Team as Prior


def geometry(k, closure=False):
    o, b, x = k.onions[0], k.plates[0], k.goals[0]
    P = k.pots
    src = (o, b)
    seeds = [(P[0], 22, 23), (P[1], 23, 22), (x, 23, 23)]
    seen = {s: i for i, s in enumerate(seeds)}
    edges = []
    ptr = []
    for i, (last, v, w) in enumerate(seeds):
        ptr.append(len(edges))
        for j, q in enumerate((v, w)):
            item = int(q <= 20)
            for shelf in k.bridge:
                grab = k.link[last, shelf]
                put = k.link[shelf, P[j]]
                end = grab + put
                if item:
                    end = max(end, q) + k.link[P[j], x]
                    val = 23
                    out = x
                else:
                    val = q - 1
                    out = P[j]
                other = v if j else w
                if other <= 20:
                    other = max(0, other - end)
                child = (out, other, val) if j else (out, val, other)
                if child not in seen:
                    seen[child] = len(seeds)
                    seeds.append(child)
                edges.append((seen[child], shelf, item, k.link[src[item], shelf], end))
                if closure and 0 < other <= 20:
                    for t in range(other):
                        q2 = (out, t, val) if j else (out, val, t)
                        if q2 not in seen:
                            seen[q2] = len(seeds)
                            seeds.append(q2)
    return seeds, np.asarray(ptr), edges


def objective(k, params, n, feed, closure, keep=False):
    # Blend two lower bounds on finish time. The consumer follows a sequence
    # of orders while the producer pays for the outward trip to each shelf.
    # The producer must return to a source after all but the final drop.
    # Subtracting the price of a plate from a return to the plate source,
    # then crediting it once per served plate, separates consecutive trips.
    a, z = np.array(params, dtype=np.int32).T
    gran = 20
    d = gran - a
    o, b, x = k.onions[0], k.plates[0], k.goals[0]
    P = k.pots
    ret = {c: np.minimum(k.link[c, o], k.link[c, b] - z) for c in k.bridge}
    final = feed + np.minimum.reduce(
        [k.link[c, p] + k.link[p, x] - ret[c] for c in k.bridge for p in P]
    )
    states, ptr, edges = geometry(k, closure=closure)
    dst = np.asarray([e[0] for e in edges])
    cost = np.asarray(
        [
            a * (qty + ret[shelf] + z * item) + d * dt
            for _, shelf, item, qty, dt in edges
        ]
    )
    V = np.full((len(states), len(a)), 10000000, np.int32)
    V[2] = 0
    tab = [V.tolist()] if keep else []
    for _ in range(1, 4 * n):
        V = np.minimum.reduceat(V[dst] + cost, ptr, axis=0)
        if keep:
            tab.append(V.tolist())
    first = [
        np.minimum.reduce(
            [
                a * (k.link[o, c] + ret[c])
                + d * (1 + k.link[o, c] + feed + k.link[c, p])
                for c in k.bridge
            ]
        )
        for p in P
    ]
    start = np.minimum(1, 1 - z)
    best = a * (start + final) + np.minimum(first[0] + V[0], first[1] + V[1])
    charge = {
        (i, j + 1): tuple(map(int, k.link[src, c] + ret[c] + z * j))
        for i, c in enumerate(k.bridge)
        for j, src in enumerate((o, b))
    }
    return best, tab, states, list(map(int, final)), charge


@lru_cache(8)
def price(k, n, feed, ncuts=6):
    o, b = k.onions[0], k.plates[0]
    prices = {0}
    for c in k.bridge:
        prices.add(k.link[c, b] - k.link[c, o])
    params = [(a, z) for a in range(21) for z in sorted(prices)]
    best, *_ = objective(k, params, n, feed, False)
    use = [(0, 0)]
    for gap in (4, 2, 1):
        for i in np.argsort(-best):
            if len(use) >= ncuts:
                break
            p = params[i]
            if any(abs(x - p[0]) + abs(y - p[1]) < gap for x, y in use):
                continue
            use.append(p)
    return max(best) / 20, tuple(use)


def tokens(k, cap, charge):
    b = len(k.bridge)
    index = {(0,) * b: 0}
    states = list(index)
    for q in states:
        if sum(bool(x) for x in q) >= cap:
            continue
        for i, x in enumerate(q):
            if x:
                continue
            for h in (1, 2):
                u = q[:i] + (h,) + q[i + 1 :]
                if u not in index:
                    index[u] = len(states)
                    states.append(u)
    typ = []
    for q in states:
        n = q.count(1)
        m = q.count(2)
        put = []
        take = []
        fees = [0] * len(charge[0, 1])
        for i, x in enumerate(q):
            if x:
                to = index[q[:i] + (0,) + q[i + 1 :]]
                take.append((i, x - 1, to))
                fees = [a + b for a, b in zip(fees, charge[i, x])]
            elif n + m < cap:
                for h in (1, 2):
                    to = index[q[:i] + (h,) + q[i + 1 :]]
                    put.append((i, h - 1, to))
        typ.append((n, m, put, take, tuple(fees)))
    return states, typ


def _schedule(k, n, cap, stages=1):
    feed, h, cuts, split = 0, 400, 5, 0.60
    width, mode = (48, 4) if cap == 2 else (120, 0)
    if stages > 1:
        cuts, split = 6, 0.55
        width, mode = (80 if cap == 2 else 384), 4
    stride = (8 * n + stages - 1) // stages
    lower, params = price(k, n, feed, cuts)
    if lower > h:
        return ()
    best, tail, states, final, charge = objective(k, params, n, feed, True, True)
    idx = {s: i for i, s in enumerate(states)}
    stock, typ = tokens(k, cap, charge)
    P = k.pots
    onion = k.onions[0]
    B = k.plates[0]
    X = k.goals[0]
    walls = k.bridge
    bins = len(walls)
    move = [(k.link[onion, c], k.link[B, c]) for c in walls]
    dist = {p: [k.link[p, b] for b in walls] for p in P + (X,)}
    deliver = [[k.link[c, p] for p in P] for c in walls]
    sell = [k.link[p, X] for p in P]

    def stockcnt(v):
        return 23 - v if v > 20 else 3

    cutlist = [(i, a, z, final[i]) for i, (a, z) in enumerate(params) if i]
    # One in-progress schedule keeps absolute release times for empty slots
    # and absolute readiness times for occupied slots. The signed meaning is
    # unambiguous because each bucket fixes the pending inventory.
    frontier = [(1, 1, 0, 2, 0, (0,) * bins, -1, None)]
    solution = []
    besttime = h + 1
    for depth in range(8 * n):
        if depth and depth % stride == 0:
            yield
        pool = {}

        def push(ao, ab, c, q, u, times, lock, prev, op):
            nonlocal besttime
            if c > h or min(ao, ab) > h + 16:
                return
            no, nb, _, _, fees = typ[u]
            m = (depth + 1 - no - nb) // 2
            left = 4 * n - m
            if not left:
                if u == 0 and q == 2 and c < besttime:
                    besttime = c
                    solution.append((prev, op))
                return
            if lock >= 0 and no + nb == cap:
                item = stock[u][lock]
                y0, v0, w0 = states[q]
                if item == 2 and min(v0, w0) > 20 or item == 1 and max(v0, w0) <= 20:
                    return
            if m:
                bound = tail[left][q]
                maximum = bound[0] + 20 * c
                if maximum > 20 * h:
                    return
                if left > no + nb:
                    for j, a, z, offset in cutlist:
                        v = (
                            bound[j]
                            + (20 - a) * c
                            + a * (min(ao, ab - z) + offset - fees[j])
                        )
                        if v > 20 * h:
                            return
                        if v > maximum:
                            maximum = v
            else:
                maximum = int(lower * 20)
            y, v, w = states[q]
            if mode == 0:
                slope = max(0, max(ao, ab) - c - 8)
                score = maximum + 0.18 * slope - 0.66 * m + 0.06 * abs(ao - c)
            else:
                lead = (no + nb) * 7
                slope = 0.75 * ao + 0.25 * ab - c - lead
                charge = max(0, slope - 4) * 1.2 + abs(slope) * 0.33
                score = maximum + charge + 2.5 * (no + nb) - 0.62 * m
                score += 0.3 * c + 1.1 * (ao - lead)
            # One state dominates a second schedule when all its times are
            # earlier and the same actions are available to both operators.
            free = stock[u]
            canonical = []
            for j, d in enumerate(times):
                if d:
                    if free[j]:
                        if m and d <= c + dist[y][j]:
                            d = 0
                    elif d <= min(ao + move[j][0], ab + move[j][1]):
                        d = 0
                canonical.append(d)
            times = tuple(canonical)
            key = (y, stockcnt(v), stockcnt(w), u, lock)
            t1 = c + v if v <= 20 else 0
            t2 = c + w if w <= 20 else 0
            clock = (ao, ab, c, t1, t2, *times)
            bucket = pool.setdefault(key, [])
            for row in bucket:
                if all(a <= b for a, b in zip(row[0], clock)):
                    return
            bucket[:] = [
                row for row in bucket if any(a > b for a, b in zip(clock, row[0]))
            ]
            node = (ao, ab, c, q, u, times, lock, (prev, op))
            bucket.append((clock, score, node))

        for ao, ab, c, q, u, times, lock, prev in frontier:
            no, nb, put, take, _ = typ[u]
            m = (depth - no - nb) // 2
            y, v, w = states[q]
            served = (m - stockcnt(v) - stockcnt(w)) // 4
            if m + no + nb < 4 * n:
                for i, bowl, target in put:
                    if (
                        bowl
                        and served + nb >= n
                        or not bowl
                        and m - served + no >= 3 * n
                    ):
                        continue
                    ready = max(times[i], (ab if bowl else ao) + move[i][bowl])
                    if ready > h - 3:
                        continue
                    news = times[:i] + (ready + feed,) + times[i + 1 :]
                    push(
                        ready + k.link[walls[i], onion],
                        ready + k.link[walls[i], B],
                        c,
                        q,
                        target,
                        news,
                        i,
                        prev,
                        ("make", i, bowl),
                    )
            for i, bowl, target in take:
                if lock >= 0 and lock != i:
                    continue
                got = max(times[i], c + dist[y][i] if m else 0)
                news = times[:i] + (got + 1 - feed,) + times[i + 1 :]
                for j, old in enumerate((v, w)):
                    if (old <= 20) != bool(bowl):
                        continue
                    done = got + deliver[i][j]
                    if bowl:
                        done = max(done, c + old) + sell[j]
                        val = 23
                        place = X
                    else:
                        val = old - 1
                        place = P[j]
                    other = v if j else w
                    if other <= 20:
                        other = max(0, other - (done - c))
                    nextq = idx[(place, other, val) if j else (place, val, other)]
                    push(ao, ab, done, nextq, target, news, -1, prev, ("take", i, j))
        if not pool:
            break
        rows = sorted(
            (q for bucket in pool.values() for q in bucket), key=itemgetter(1)
        )
        if mode and len(rows) > width and cap >= 2:
            ends = [0, 0]
            limits = [int(width * split), width - int(width * split)]
            frontier = []
            extras = []
            for clock, value, q in rows:
                level = int(sum(typ[q[4]][:2]) >= 2)
                if ends[level] < limits[level]:
                    frontier.append(q)
                    ends[level] += 1
                elif len(extras) < width:
                    extras.append(q)
                if len(frontier) == width:
                    break
            if len(frontier) < width:
                frontier.extend(extras[: width - len(frontier)])
        else:
            frontier = [q for clock, v, q in rows[:width]]
    path = []
    if solution:
        p = solution[-1]
        while p:
            p, q = p
            path.append(q)
    return tuple(reversed(path))


class SupplyPlan:
    """Resume the board-only search at deterministic layer boundaries."""

    def __init__(self, k, n, cap, stages):
        self.source = _schedule(k, n, cap, stages)
        self.done = 0
        self.jobs = ()

    def until(self, stage):
        while self.source is not None and self.done < stage:
            self.done += 1
            try:
                next(self.source)
            except StopIteration as stop:
                self.jobs = stop.value
                self.source = None
        return self.jobs


@lru_cache(8)
def search(k, n, cap):
    return SupplyPlan(k, n, cap, 1).until(1)


@lru_cache(1)
def planning_room(k):
    return {}


def wider(k, n, cap):
    room = planning_room(k)
    if (n, cap) not in room:
        stages = 7 if cap == 2 else (5 if n <= 12 else 9)
        room[n, cap] = SupplyPlan(k, n, cap, stages)
    return room[n, cap]


def realize(k, z, feed, schedule, h):
    s, t = z[feed], z[1 - feed]
    A = []
    C = []
    hand = z[2 + feed]
    if hand not in (1, 3) or z[3 - feed] != 1 or z[4:] != ((23, 23), ()):
        return (), 0
    release = {}
    waiting = {}
    pot = [0, 0]
    count = 0
    for which, i, j in schedule:
        shelf = k.bridge[i]
        if which == "make":
            if hand == 3:
                if j:
                    return (), 0
                hand = 1
            else:
                path, s = walk(k, s, k.plates[0] if j else k.onions[0])
                A.extend(path)
            delivery, s = walk(k, s, shelf)
            A.extend([4] * (release.get(i, 0) - len(A) - len(delivery)))
            A.extend(delivery)
            assert i not in waiting
            waiting[i] = len(A) + feed, j
        else:
            start, bowl = waiting.pop(i)
            pick, t = walk(k, t, shelf)
            C.extend([4] * (start - len(pick) - len(C)))
            C.extend(pick)
            release[i] = len(C) + 1 - feed
            fill, t = walk(k, t, k.pots[j])
            if bowl:
                C.extend([4] * (pot[j] - len(C) - len(fill)))
                C.extend(fill)
                serve, t = walk(k, t, k.goals[0])
                C.extend(serve)
                pot[j] = 0
                if len(C) <= h:
                    count += 1
            else:
                C.extend(fill)
                pot[j] += 1
                if pot[j] == 3:
                    pot[j] = len(C) + 20
    return tuple(
        zip_longest(C, A, fillvalue=4) if feed else zip_longest(A, C, fillvalue=4)
    )[:h], count


def anchors(k, z, path, window=52):
    left = []
    served = 0
    for i, (a, b) in enumerate(path[:window]):
        if not i or 5 in path[i - 1]:
            left.append((i, z, served))
        z, r = step(k, z, a, b)
        served += r
    return left


def events(k, z, path, window=64):
    active = []
    ops = []
    for i, (a, b) in enumerate(path[: window + 18]):
        if (not i or 5 in path[i - 1]) and i < window:
            active.append((i, z[2:], len(ops)))
        for j, act in enumerate((a, b)):
            if act != 5:
                continue
            s = z[j]
            target = s // 4 + (-k.w, k.w, 1, -1)[s % 4]
            ops.append((j, i, target))
        z, _ = step(k, z, a, b)
    result = {}
    for t, key, start in active:
        nxt = [None, None]
        for j, u, c in ops[start:]:
            if nxt[j] is None:
                nxt[j] = (u, c)
            if all(nxt):
                result.setdefault(key, []).append(tuple(nxt))
                break
    return result


def join(k, obs, old, initial, schedule, h, goal):
    if not schedule:
        return ()
    feeder = int(initial[1] in k.feed)
    nominal, count = realize(k, initial, feeder, schedule, 470)
    if count < goal:
        return ()
    points = events(k, initial, nominal)
    reach = anchors(k, obs, old)
    shift = []
    # The next interaction on each side fixes its pose. Replace the walk
    # leading to each one and then apply one common time shift to both tails.
    for t, state, already in reach:
        for (u, c), (v, d) in points.get(state[2:], ()):
            delay = max(k.dist[c][state[0]] - u - 1, k.dist[d][state[1]] - v - 1)
            finish = t + len(nominal) + delay
            if finish <= h or already:
                shift.append((finish, t, delay, state, u, c, v, d))
    for finish, t, delay, state, u, c, v, d in sorted(shift)[:8]:
        a, _ = walk(k, state[0], c)
        b, _ = walk(k, state[1], d)
        left = (
            (4,) * (u + 1 + delay - len(a))
            + a
            + tuple(row[0] for row in nominal[u + 1 :])
        )
        right = (
            (4,) * (v + 1 + delay - len(b))
            + b
            + tuple(row[1] for row in nominal[v + 1 :])
        )
        proposal = (old[:t] + tuple(zip(left, right)))[:h]
        z = obs
        served = 0
        for x, y in proposal:
            z, n = step(k, z, x, y)
            served += n
        if served >= goal:
            return proposal
    return ()


@lru_cache(8)
def supported(k):
    if not (
        1 <= len(k.bridge) <= 7
        and len(k.pots) == 2
        and len(k.onions) == len(k.plates) == len(k.goals) == 1
    ):
        return False
    # Distances between jobs are exact when every working station has a
    # unique face on its side, including each of the shared counters.
    for c in k.onions + k.plates + k.pots + k.goals:
        if sum(v == 1 for v in k.dist[c].values()) != 1:
            return False
    for c in k.bridge:
        sides = sorted(s in k.feed for s, v in k.dist[c].items() if v == 1)
        if sides != [False, True]:
            return False
    return True


class Team(Prior):
    def pair(self, obs):
        t = obs["step"]
        if (
            t == 2
            and self.k is not None
            and self.start == 0
            and supported(self.k)
            and len(self.actions) > 12
        ):
            z = encode(self.k, obs)
            i = int(z[1] in self.k.feed)
            if z[2 + i] in (1, 3) and z[3 - i] == 1 and z[4:] == ((23, 23), ()):
                goal = 1 + realized(self.k, z, self.actions[t:], 400 - t, self.option)
                if 1 <= goal <= 27:
                    self.transport = self.refill = (z, goal)
        if t in (3, 5, 6, 7, 9, 10, 11) and getattr(self, "refill", None):
            _, goal = self.refill
            stage = t - 2 - (t > 4) - (t > 8)
            wider(self.k, goal, 2).until(stage)
        if t in (4, 8, 12) and getattr(self, "transport", None):
            z, goal = self.transport
            if t == 4:
                self.short = search(self.k, goal, 2)
            elif t == 8:
                self.long = search(self.k, goal, 3)
            else:
                current = encode(self.k, obs)
                for jobs in (self.short, self.long):
                    if not jobs:
                        continue
                    new = join(
                        self.k, current, self.actions[t:], z, jobs, 400 - t, goal
                    )
                    if new:
                        self.actions = self.actions[:t] + new
                        break
                self.transport = None
        if 12 <= t <= 21 and getattr(self, "refill", None):
            initial, goal = self.refill
            if t == 12:
                current = encode(self.k, obs)
                before = realized(self.k, current, self.actions[t:], 400 - t, self.option)
                if before >= goal:
                    self.refill = None
                jobs = wider(self.k, goal, 2).until(7)
            else:
                jobs = wider(self.k, goal, 3).until(t - 12)
            due = 17 if goal <= 12 else 21
            if self.refill and t in (12, due):
                if jobs:
                    current = encode(self.k, obs)
                    new = join(self.k, current, self.actions[t:], initial, jobs, 400 - t, goal)
                    if new:
                        self.actions = self.actions[:t] + new
                        self.refill = None
                if t == due:
                    self.refill = None
        return super().pair(obs)
