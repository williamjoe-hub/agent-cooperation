"""Index repeated transitions of the adaptive navigation planner on connected kitchens."""

from functools import lru_cache
from operator import itemgetter
from robust import Robust, TRAITS, STATIC, WANDER, COORDINATED, intent
from cross import retreat, serve
from dynamics import step, decode, advance17
from work13 import area
import express25
from express25 import available, clipped, value


@lru_cache(32768)
def instruction(k, q, v, h, timers, items, mode):
    # The station choice is independent of occupancy. Resolve detours separately.
    margin, progress, pref = TRAITS[mode]
    choices = []
    d = k.dist

    def add(c, base):
        choices.append((base + d[c][q], -c if mode == 1 else c, c))

    if v == 9:
        for c in k.goals:
            add(c, 0)
    elif v == 3:
        for p, t in zip(k.pots, timers):
            if t > 20:
                add(p, progress * (t - 21) + (k.pot_cost[p] * 0.6 if pref else 0))
    elif v == 5:
        for p, t in zip(k.pots, timers):
            if t <= 20:
                add(p, 0.4 * t)
    else:
        for c, w in items:
            if w == 9:
                add(c, -32)
        need = max(timers) > 20
        if need:
            for c in k.onions:
                add(c, 2)
            for c, w in items:
                if w == 3:
                    add(c, 0)
        if min(timers) <= 20 and h != 5 and pref != 2:
            for c in k.plates + tuple(c for c, w in items if w == 5):
                if (
                    not need
                    or min(
                        t - d[c][q] - k.link[c, p]
                        for p, t in zip(k.pots, timers)
                        if t <= 20
                    )
                    <= margin
                ):
                    add(c, -16)
    if not choices and v in (3, 5):
        stock = dict(items)
        for c in k.counters:
            if c not in stock:
                add(c, 0)
    if not choices:
        return None, 4, q
    c = min(choices)[2]
    a = k.first[c][q]
    return c, a, k.moves[q][a]


def target(k, q, v, h, timers, items, mode):
    return instruction(k, q, v, h, timers, items, mode)[0]


def motion(k, q, x, v, h, timers, items, mode):
    c = target(k, q, v, h, timers, items, mode)
    if c is None:
        return 4
    a = k.first[c][q]
    if a < 4 and k.moves[q][a] // 4 == x:
        b = k.detour(q, x, c)
        return b if b >= 0 else 4
    return a


def leg(k, i, style, stage, state, c):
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
    moves = []
    changes = []
    blocked = None
    earned = 0
    for t in range(22):
        a = first[s] if first is not None else 4
        if style < STATIC:
            station, b, other = instruction(k, q, v, h, ts, it, style)
            if b < 4 and other // 4 == s // 4:
                b = k.detour(q, s // 4, station)
                if b < 0:
                    b = 4
                other = k.moves[q][b]
        elif style >= COORDINATED:
            z = (q, s, v, h, ts, it) if i else (s, q, h, v, ts, it)
            b = intent(k, z, 1 - i, style)
            other = k.moves[q][b]
        else:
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
                elif style == STATIC:
                    if moves:
                        break
                    a = 4
                    moves.append(a)
                    ts = advance17(ts)
                    break
                elif other // 4 == q // 4:
                    a = retreat(k, s, other // 4)
                else:
                    a = 4
        moves.append(a)
        if a == 5 or b == 5:
            z = (q, s, v, h, ts, it) if i else (s, q, h, v, ts, it)
            z, r = step(k, z, *((b, a) if i else (a, b)))
            earned += r
            if z[2 + i] != h:
                return z, earned, tuple(moves), tuple(changes)
            s, q, ts, it = z[i], z[1 - i], z[4], z[5]
            if z[3 - i] != v:
                v = z[3 - i]
                changes.append((t + 1, ts, z[2], z[3], len(it), earned))
        else:
            own = k.moves[s][a]
            if own // 4 == other // 4 or (own // 4 == q // 4 and other // 4 == s // 4):
                own, other = s // 4 * 4 + own % 4, q // 4 * 4 + other % 4
            s, q = own, other
            ts = advance17(ts)
    z = (q, s, v, h, ts, it) if i else (s, q, h, v, ts, it)
    return z, earned, tuple(moves), tuple(changes)


class Graph(express25.Graph):
    def grow(self, n):
        k, i = self.k, self.i
        z = self.z[n]
        edges = []
        self.expansions += 1
        for c in available(k, z[i], z[i + 2], z[3 - i], z[4], z[5], self.stage):
            end, r, seq, changes = leg(k, i, self.style, self.stage, z, c)
            child = self.index.get(end)
            if child is None:
                child = self.add(end)
            edges.append((child, r, len(seq), self.values[child], seq, changes))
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
    while _GRAPHS and (len(_GRAPHS) >= 6 or size > 150000):
        size -= len(_GRAPHS.pop(next(iter(_GRAPHS))).z)
    _GRAPHS[key] = g
    return g


graph.cache_clear = _GRAPHS.clear


@lru_cache(4096)
def solve(k, i, style, start, remaining, cap, width, cost, preference, terminal, stage):
    """Run the original six-tick buckets and stable tie order on integer keys."""
    g = graph(k, i, style, stage)
    # Bound memoized states between requests. Rebuilding gives the same result.
    if len(g.z) > 50000:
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
            b = intent(k, z, 1 - i, style)
            z, _ = step(k, z, *((b, a) if i else (a, b)))
    return tuple(answer)


class Indexed(Robust):
    def choose(self, z, remaining):
        style = self.mode
        if style in (STATIC, WANDER):
            return super().choose(z, remaining)
        if self.plan and self.plan[-1][0] != z:
            self.plan.clear()
        if not self.plan:
            seq = solve(
                self.k,
                self.i,
                style,
                z,
                min(remaining, 68),
                67,
                8,
                0.026,
                0.003,
                0.84,
                True,
            )
            self.plan = list(reversed(seq))
        if self.plan and self.wait < 28:
            _, a = self.plan.pop()
        else:
            self.plan.clear()
            a = self.ctrl.act(decode(self.k, z, 400 - remaining), self.i)
        self.last = a
        return a


def enable(e):
    g = e.response.generic
    if type(g) is Robust and area(e.k) >= 0:
        improved = Indexed.__new__(Indexed)
        vars(improved).update(vars(g))
        e.response.generic = improved


def choose(e, obs, old):
    enable(e)
    return express25.choose(e, obs, old)
