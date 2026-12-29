"""Compact exact graph for the environment's three deterministic response predictors."""

from functools import lru_cache
from operator import itemgetter
from cross import Cross, predict, intend, serve, retreat, VALUES, HAND
from dynamics import advance17, step, decode
from work13 import area


@lru_cache(8192)
def available(k, s, u, v, ts, it, stage):
    # Connected kitchens use only the other player's inventory at this stage.
    return tuple(Cross.options17(k, 0, stage, (s, s, u, v, ts, it))) or (None,)


@lru_cache(65536)
def project(q, v, h, timers, items, k, style):
    b = intend(k, q, v, h, timers, items, style)
    if b < 0:
        b = 4
    return b, k.moves[q][b]


def leg(k, i, style, stage, state, c):
    """Equivalent to Cross.expansion(...,22). Keep a short event log for truncation."""
    s, q, h, v, ts, it = (
        state[i],
        state[1 - i],
        state[i + 2],
        state[3 - i],
        state[4],
        state[5],
    )
    first = k.first[c] if c is not None else None
    if stage and c in k.pots and h == 5:
        first = serve(k, c, s, ts[k.pots.index(c)])
    prev = blocked = None
    delay = earned = 0
    moves = []
    changes = []
    for t in range(22):
        a = first[s] if first is not None else 4
        b, other = project(q, v, h, ts, it, k, style)
        if b < 4 and other // 4 == s // 4:
            b, other = 4, q
        if a < 4:
            if blocked is not None:
                x = k.detour(s, blocked, c)
                if x >= 0:
                    a = x
            if k.moves[s][a] // 4 == other // 4:
                x = k.detour(s, other // 4, c)
                if x >= 0:
                    a = x
                    blocked = other // 4
                elif other // 4 == q // 4:
                    a = retreat(k, s, q // 4)
                else:
                    a = 4
        moves.append(a)
        previous_timers = ts
        if a == 5 or b == 5:
            z = (q, s, v, h, ts, it) if i else (s, q, h, v, ts, it)
            z, r = step(k, z, *((b, a) if i else (a, b)))
            earned += r
            if z[2 + i] != h:
                return z, earned, tuple(moves), tuple(changes)
            own, other, ts, it = z[i], z[1 - i], z[4], z[5]
            if z[3 - i] != v:
                v = z[3 - i]
                changes.append((t + 1, ts, z[2], z[3], len(it), earned))
        else:
            own = k.moves[s][a]
            if own // 4 == other // 4 or (own // 4 == q // 4 and other // 4 == s // 4):
                own, other = s // 4 * 4 + own % 4, q // 4 * 4 + other % 4
            ts = advance17(ts)
        stop = False
        if a == 5 or own == s or own == prev:
            delay += 1
            if delay >= 3 and (c not in k.pots or h != 5 or min(previous_timers) > 20):
                stop = True
        prev, s, q = s, own, other
        if stop:
            break
    z = (q, s, v, h, ts, it) if i else (s, q, h, v, ts, it)
    return z, earned, tuple(moves), tuple(changes)


@lru_cache(16384)
def value(ts, h, v, n, dt):
    p0, p1 = ts
    if 0 < p0 <= 20:
        p0 = max(0, p0 - dt)
    if 0 < p1 <= 20:
        p1 = max(0, p1 - dt)
    return VALUES[p0] + VALUES[p1] + HAND[h] + HAND[v] + 0.02 * min(3, n)


def clipped(state, changes, rem):
    # Before the last interaction this cook keeps the same inventory.
    # The most recent partner event fixes the inventory and timer origin.
    if changes:
        for t, ts, h, v, n, r in reversed(changes):
            if t <= rem:
                return r, value(ts, h, v, n, rem - t)
    return 0, value(state[4], state[2], state[3], len(state[5]), rem)


class Graph:
    """Memoize immutable board transitions. Node numbers never break ties."""

    def __init__(self, k, i, style, stage):
        self.k = k
        self.i = i
        self.style = style
        self.stage = stage
        self.clear()

    def clear(self):
        self.index = {}
        self.z = []
        self.arcs = []
        self.values = []
        self.expansions = 0

    def add(self, z):
        n = len(self.z)
        self.index[z] = n
        self.z.append(z)
        self.arcs.append(None)
        self.values.append(value(z[4], z[2], z[3], len(z[5]), 0))
        return n

    def grow(self, n):
        k, i = self.k, self.i
        z = self.z[n]
        edges = []
        self.expansions += 1
        for c in available(k, z[i], z[i + 2], z[3 - i], z[4], z[5], self.stage):
            end, earned, seq, changes = leg(k, i, self.style, self.stage, z, c)
            child = self.index.get(end)
            if child is None:
                child = self.add(end)
            edges.append((child, earned, len(seq), self.values[child], seq, changes))
        self.arcs[n] = tuple(edges)
        return edges


# Separate navigation styles can alternate across the two simultaneously evaluated
# roles. Retain up to six small graphs, at most three full graphs' worth of states.
_GRAPHS = {}


def graph(k, i, style, stage):
    key = k, i, style, stage
    g = _GRAPHS.pop(key, None)
    if g is None:
        g = Graph(k, i, style, stage)
    size = len(g.z) + sum(len(other.z) for other in _GRAPHS.values())
    while _GRAPHS and (len(_GRAPHS) >= 6 or size > 495000):
        size -= len(_GRAPHS.pop(next(iter(_GRAPHS))).z)
    _GRAPHS[key] = g
    return g


graph.cache_clear = _GRAPHS.clear


@lru_cache(4096)
def solve(k, i, style, start, remaining, cap, width, cost, preference, terminal, stage):
    """Run the original six-tick buckets and stable tie order on integer keys."""
    g = graph(k, i, style, stage)
    # Bound memoized states between requests. Rebuilding gives the same result.
    if len(g.z) > 165000:
        g.clear()
    idx = g.index.get(start)
    if idx is None:
        idx = g.add(start)
    h = min(cap, remaining)
    pools = [None] * (h + 1)
    pools[0] = {idx: (0, idx, 0, 0, 0.0, None, None)}
    seen = [None] * (2 * h + 3)
    weight = terminal if remaining > h else 0.15
    score = -9999
    winner = None
    key = itemgetter(0)
    values, arcs, grow, states = g.values, g.arcs, g.grow, g.z
    for slot, pool in enumerate(pools):
        if not pool:
            continue
        # Equivalent scores keep the first generated station.
        frontier = pool.values()
        if len(pool) > 1 or width < 1:
            frontier = sorted(frontier, key=key, reverse=True)[:width]
        for node in frontier:
            _, state, t, n, bonus, _, _ = node
            base = values[state]
            edges = arcs[state]
            if edges is None:
                edges = grow(state)
            for child, r, duration, pot, seq, changes in edges:
                dt = t + duration
                if dt >= h:
                    if dt > h:
                        r, pot = clipped(states[state], changes, h - t)
                    v = n + r + pot * weight + bonus
                    if v > score:
                        score = v
                        winner = node, seq if dt == h else seq[: h - t]
                    continue
                count = n + r
                visited = seen[count]
                if visited is None:
                    visited = seen[count] = {}
                elif visited.get(child, 999) <= dt:
                    continue
                visited[child] = dt
                extra = bonus + (h - dt) * preference * (r + pot - base)
                # Allocate only the time buckets reached by this beam.
                bucket = dt // 6
                if bucket <= slot:
                    bucket = slot + 1
                target = pools[bucket]
                if target is None:
                    target = pools[bucket] = {}
                rank = count + pot + extra - cost * dt
                prior = target.get(child)
                if prior is None or prior[0] < rank:
                    target[child] = rank, child, dt, count, extra, node, seq
        pools[slot] = None
    if winner is None:
        return ()
    node, tail = winner
    chain = [tail]
    while node[5] is not None:
        chain.append(node[6])
        node = node[5]
    answer = []
    z = start
    for seg in reversed(chain):
        for a in seg:
            answer.append((z, a))
            if len(answer) == 20:
                return tuple(answer)
            b = predict(k, z, 1 - i, style)
            z, _ = step(k, z, *((b, a) if i else (a, b)))
    return tuple(answer)


class Indexed(Cross):
    def policy(self, state, remaining):
        k, i = self.k, self.role
        j = 1 - i
        if self.prev is not None:
            self.idle = self.idle + 1 if self.prev[2:4] == state[2:4] else 0
            for style in range(3):
                b = predict(k, self.prev, j, style)
                v, _ = step(k, self.prev, *((b, self.last) if i else (self.last, b)))
                if (v[j], v[2 + j]) != (state[j], state[2 + j]):
                    self.scores[style] += 1
            self.style = min(range(3), key=self.scores.__getitem__)
        self.prev = state
        self.steps += 1
        if self.plan and self.plan[0][0] != state:
            self.plan.clear()
        if (self.steps > 20 and min(self.scores) > 0.42 * self.steps) or self.idle > 22:
            self.plan.clear()
            self.last = self.fallback.act(decode(k, state, 400 - remaining), i)
            return self.last
        if not self.plan:
            self.plan.extend(
                solve(
                    k,
                    i,
                    self.style,
                    state,
                    min(self.horizon + 1, remaining),
                    self.horizon,
                    self.beam,
                    self.cost,
                    self.preference,
                    self.terminal,
                    self.stage,
                )
            )
        if not self.plan:
            a = self.fallback.act(decode(k, state, 400 - remaining), i)
        else:
            _, a = self.plan.popleft()
        self.last = a
        return a


def enable(e):
    """Switch a single episode after it leaves coordinated play."""
    ref = e.response.reference
    if type(ref) is Cross and area(e.k) >= 0:
        fresh = Indexed(ref.option, ref.role)
        # Preserve the first response and any earlier transition estimates.
        vars(fresh).update(vars(ref))
        e.response.reference = fresh


def choose(e, obs, old):
    import united24

    enable(e)
    return united24.choose(e, obs, old)

