"""Two independent clocks for exchange routes and a portfolio of cooperative schedules."""

from functools import lru_cache
from operator import itemgetter
from team import _route, _choices, _deadline, _progress, _segment, solve as original
from coord import connect
from core import kitchen, Controller
from dynamics import encode, step


@lru_cache(4096)
def walk(k, s, g):
    path = _route(k, s, g, 0)
    return tuple(a for a, _ in path), path[-1][1]


@lru_cache(4096)
def contacts(k, s, t, bowl):
    # A single supply trip, paired with all worthwhile receiving locations.
    rows = []
    source = min(k.plates if bowl else k.onions, key=lambda p: k.dist[p][s])
    first, at = walk(k, s, source)
    for b in k.bridge:
        left, x = walk(k, at, b)
        right, y = walk(k, t, b)
        for pi, p in enumerate(k.pots):
            place, z = walk(k, y, p)
            finish = ()
            if bowl:
                goal = min(k.goals, key=lambda g: k.dist[g][z])
                finish, z = walk(k, z, goal)
            rows.append((pi, b, first + left, right, place, finish, x, z))
    return rows


@lru_cache(128)
def relay(k, feed, option):
    """Optimize a sequence of interactions over two asynchronously moving cooks."""
    source = k.onions[0]
    s = next(q for q, d in k.dist[source].items() if d == 1 and q in k.feed)
    t = next(q for q, d in k.dist[k.bridge[0]].items() if d == 1 and q not in k.feed)
    # Track the last pickup from each occupied exchange slot.
    # A bridge can be reused only after its item was collected.
    beam = [(0, 0, s, t, 0, 0, (), None)]
    best = (0, 0, None)
    lag = feed
    for depth in range(88):
        pool = {}
        for a, c, s, t, v, w, pick, prefix in beam:
            if c >= 400:
                continue
            release = dict(pick)
            for bowl in (False, True):
                if bowl and max(v, w) < 3:
                    continue
                if not bowl and min(v, w) >= 3:
                    continue
                for pi, b, left, right, serve, finish, x, y in contacts(k, s, t, bowl):
                    old = w if pi else v
                    if (old >= 3) != bowl:
                        continue
                    placed = max(a + len(left), release.get(b, 0) + 1 - lag)
                    got = max(c + len(right) if depth else 0, placed + lag)
                    end = got + len(serve)
                    if bowl:
                        end = max(end, old) + len(finish)
                        new = 0
                    else:
                        new = old + 1 if old != 2 else end + 20
                    if end > 400:
                        continue
                    i, j = (v, new) if pi else (new, w)
                    d = (depth + 1 - min(i, 3) - min(j, 3)) // 4
                    score = (
                        max(placed, end)
                        + 0.24 * (placed + end)
                        + 0.075 * (max(0, i - end) + max(0, j - end))
                        - 4.5 * d
                    )
                    key = (x, y, min(i, 3), min(j, 3), b)
                    if key in pool and pool[key][0] <= score:
                        continue
                    retain = tuple((p, u) for p, u in pick if p != b and u > placed)
                    if got >= placed:
                        retain += ((b, got),)
                    node = (prefix, (left, right, serve, finish, placed, got, end, b))
                    if bowl and (d, -end) > best[:2]:
                        best = (d, -end, node)
                    pool[key] = (score, (placed, end, x, y, i, j, retain, node))
        if not pool:
            break
        beam = [e[1] for e in sorted(pool.values(), key=itemgetter(0))[:95]]
    plan = []
    node = best[-1]
    while node:
        node, record = node
        plan.append(record)
    return tuple(reversed(plan))


def hand(k, state, option):
    feed = int(state[1] in k.feed)
    plan = relay(k, feed, option)
    if not plan:
        return ()
    _, _, _, _, placed, got, end, b = plan[0]
    travel, _ = walk(k, state[feed], k.onions[0])
    arrival, _ = walk(k, state[1 - feed], b)
    delay = max(len(travel) - 1, len(arrival) - got)
    one = []
    two = []
    for j, (left, right, serve, finish, a, g, c, b) in enumerate(plan):
        if not j:
            left = travel + left[1:]
            right = arrival
        one.extend([4] * (a + delay - len(left) - len(one)))
        one.extend(left)
        two.extend([4] * (g + delay - len(right) - len(two)))
        two.extend(right)
        two.extend([4] * (c + delay - len(serve) - len(finish) - len(two)))
        two.extend(serve)
        two.extend(finish)
    one.extend([4] * (len(two) - len(one)))
    return tuple(zip(two, one) if feed else zip(one, two))[:400]


def utility(k, state, actions):
    n = 0
    last = 0
    for t, (a, b) in enumerate(actions):
        state, r = step(k, state, a, b)
        if r:
            n += r
            last = t + 1
    return n, -last


@lru_cache(32768)
def _potential(k, z, option, mode):
    s, t, a, b, pots, items = z
    q = 0
    for p, tm in zip(k.pots, pots):
        mult = (
            1
            if mode != 2
            else max(
                0.85, min(1.16, k.pot_cost[p] / max(1, sum(k.pot_cost.values()) * 0.5))
            )
        )
        if tm > 20:
            q += (23 - tm) * 1.88 * mult
        else:
            q += 5.64 * mult + (20 - tm) * 0.045
    for pos, inv, oi in ((s, a, b), (t, b, a)):
        if inv == 1:
            dest = k.onions
            if min(pots) <= 20 and oi != 5:
                dest += k.plates
            dist = min(k.dist[p][pos] for p in dest)
            q -= dist * 0.125
        elif inv == 3:
            dist = min(
                k.dist[p][pos] + (0 if timer > 20 else 5)
                for p, timer in zip(k.pots, pots)
            )
            q += 1.75 - dist * 0.13
        elif inv == 5:
            dist = min(max(k.dist[p][pos], timer + 1) for p, timer in zip(k.pots, pots))
            q += 1.56 - dist * 0.094
        else:
            q += 2.30 - min(k.dist[g][pos] for g in k.goals) * 0.15 + 6.45
    for c, h in items:
        q += 1.22 if h != 9 else 7.7
    if mode == 1:
        q = 0.40 * q + 0.60 * _progress(k, z, option)
    return q


@lru_cache(16384)
def candidates(k, pose, h):
    if h == 9:
        pool = k.goals
    else:
        pool = k.pots
    if h == 1:
        return ()
    best = []
    for p in pool:
        by = []
        for c in k.counters:
            if sum(c + d in k.floor for d in (-k.w, k.w, 1, -1)) < 2:
                continue
            lhs = k.dist[c][pose]
            rhs = k.link[c, p]
            gain = k.dist[p][pose] - lhs - rhs
            if gain >= -2 and (lhs <= k.dist[p][pose] - 1):
                by.append((gain, -abs(lhs - rhs), -lhs, c))
        by.sort(reverse=True)
        if by:
            best.append(by[0][-1])
    return tuple(dict.fromkeys(best))


@lru_cache(4096)
def staged(k, z):
    children = _choices(k, z)
    left_pos, r, a, b, pots, items = z
    if items or a == b == 1:
        return children
    take = [(p, 0) for p, v in zip(k.pots, pots) if v > 20]
    wait = [(p, v) for p, v in zip(k.pots, pots) if v <= 20]

    def goals(h, peer):
        if h == 9:
            return [(g, 0) for g in k.goals]
        if h == 3:
            return take or [(p, 30) for p, v in wait]
        if h == 5:
            return wait
        options = []
        if take:
            options.extend((o, 0) for o in k.onions)
        if wait and peer != 5:
            options.extend((o, 0) for o in k.plates)
        return options

    extra = []
    for flip, pose, h, peer in ((0, left_pos, a, b), (1, r, b, a)):
        if h == 1:
            continue
        for c in candidates(k, pose, h):
            options = goals(peer, h)
            if peer == 1:
                options.append((c, k.dist[c][pose] - 1 if not flip else 30))
            for target, delay in options:
                seg = (
                    _segment(k, left_pos, r, target, c, delay, 0)
                    if flip
                    else _segment(k, left_pos, r, c, target, 0, delay)
                )
                if not seg:
                    continue
                moves, x, y = seg
                m = len(moves)
                timers = tuple(max(0, u - m + 1) if u <= 20 else u for u in pots)
                nxt, inc = step(
                    k,
                    (x, y, a, b, timers, items),
                    *(5 if v == 5 else 4 for v in moves[-1]),
                )
                if nxt[2:4] != (a, b):
                    extra.append((nxt, inc, moves))
    return children + extra


def altplan(k, state, option, width, coefficient, mode):
    # Scheduling at the boundaries between two station interactions.
    states = [(state, 0, 0, None)]
    best = (0, 0, None)
    visited = {}
    for depth in range(215):
        pool = {}
        for z, t0, r, prev in states:
            for nxt, inc, actions in staged(k, z) if mode == 0 else _choices(k, z):
                t = t0 + len(actions)
                if t > 400:
                    continue
                n = r + inc
                key = nxt, n
                if t >= visited.get(key, 999):
                    continue
                visited[key] = t
                score = (9 * n + _potential(k, nxt, option, mode)) * coefficient - t
                if t > 361:
                    score += coefficient * _deadline(k, nxt, 400 - t)
                if inc and (n, -t) > best[:2]:
                    best = (n, -t, (prev, actions))
                if nxt not in pool or score > pool[nxt][0]:
                    pool[nxt] = score, (nxt, t, n, (prev, actions))
        if not pool:
            break
        states = [
            s for _, s in sorted(pool.values(), key=itemgetter(0), reverse=True)[:width]
        ]
    node = best[2]
    parts = []
    while node:
        node, moves = node
        parts.append(moves)
    return tuple(a for part in reversed(parts) for a in part)


@lru_cache(128)
def starts(k, option):
    o = k.onions[0]
    source = next(iter(k.dist[o]))
    near = next(pos for pos in k.dist[o] if pos // 4 != source // 4)
    p = min(k.pots, key=k.pot_cost.get)
    dest = next(pos for pos in k.dist[p] if pos // 4 != source // 4)
    h = min(k.link[o, p] for p in k.pots)
    eta = min(43, max(20, h * 3.8 + 7)) / 9
    records = []
    # Longer routes are also candidates for passing items asynchronously.
    alternatives = [(dest, 0.79, 60, 1), (near, 0.73, 46, 2)]
    if h >= 5:
        alternatives.append((near, 0.93, 48, 0))
    for peer, wt, width, mode in alternatives:
        z = (source, peer, 1, 1, tuple(23 for p in k.pots), ())
        moves = altplan(k, z, option, width, eta * wt, mode)
        ms = tuple((b, a) for a, b in moves)
        for initial, path in ((z, moves), ((peer, source) + z[2:], ms)):
            ds = []
            state = initial
            for t, (a, b) in enumerate(path):
                state, inc = step(k, state, a, b)
                if inc:
                    ds.extend([t + 1] * inc)
            if not ds:
                continue
            targets = tuple(
                s if next((a[i] for a in path if a[i] != 4), 4) == 5 else -(s // 4)
                for i, s in enumerate(initial[:2])
            )
            records.append((targets, ds, path))
    return records


def dynamic(k, z, option):
    return (connect(k, z, starts(k, option)) or ())[:400]


@lru_cache(256)
def solve(k, state, horizon, option):
    # Test candidates by actual simulation. The first action pair, when
    # already on a validated joint route, determines the synchronization.
    base = original(k, state, horizon, option)
    if horizon != 400 or len(k.pots) != 2 or state[2:] != (1, 1, (23, 23), ()):
        return base
    if k.feed and not k.bridge:
        return base
    if k.bridge:
        candidate = hand(k, state, option)
    else:
        if any(len(k.dist[p]) != len(k.moves) for p in k.onions + k.plates + k.pots + k.goals + k.counters):
            return base
        candidate = dynamic(k, state, option)
    return max((base, candidate), key=lambda a: utility(k, state, a))


class Team:
    def __init__(self, option):
        self.option = option
        self.backup = Controller(option, True, True, 0)
        self.k = None

    def pair(self, obs):
        if self.k is None:
            self.k = kitchen(obs)
            self.start = obs["step"]
            self.actions = solve(
                self.k, encode(self.k, obs), obs["remaining"], self.option
            )
        i = obs["step"] - self.start
        if i < len(self.actions):
            return list(self.actions[i])
        return self.backup.pair(obs)
