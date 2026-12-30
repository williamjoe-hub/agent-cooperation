"""Deterministic cooperative planning over pairs of interaction paths."""

from collections import defaultdict
from functools import lru_cache
from operator import itemgetter
from core import kitchen, Controller, PROFILES
from dynamics import encode, step


@lru_cache(65536)
def _route(k, s, target, earliest):
    if target is None:
        return ((4, s),) * 32
    plan = []
    while True:
        a = k.first[target][s]
        s = k.moves[s][a]
        if a == 5:
            if len(plan) < earliest:
                plan.extend([(4, s)] * (earliest - len(plan)))
            plan.append((5, s))
            return tuple(plan)
        plan.append((a, s))


@lru_cache(64)
def _floor_mask(k):
    return sum(1 << p for p in k.floor)


@lru_cache(4096)
def _cells(k, dest):
    # Reverse BFS order already gives increasing distance. Apart from
    # interaction poses, orientation has no effect on a move's cost.
    targets = k.dist[dest] if dest is not None else k.moves
    return tuple(dict.fromkeys(s >> 2 for s in targets))


@lru_cache(65536)
def _follow(k, s, dest, block, leader):
    """Reserve a path for the leader, then use bitset reachability for its peer."""
    w, floor = k.w, _floor_mask(k)
    cells = 1 << (s >> 2)
    history = []
    for _, nxt in leader:
        nb = nxt >> 2
        history.append((cells, block, nb))
        # Forbid crossing the leader's edge and occupying its next square.
        free = cells & ~(1 << nb)
        direct = free | (free << w) | (free >> w) | (free << 1) | (free >> 1)
        if cells != free:
            east = 1 << nb
            direct |= ((east << w) | (east >> w) | (east << 1) | (east >> 1)) & ~(
                1 << block
            )
        cells = direct & floor & ~(1 << nb)
        if not cells:
            return None, 999
        block = nb
    for p in _cells(k, dest):
        if cells >> p & 1:
            break
    path = []
    for cells, block, nb in reversed(history):
        if p == block:
            cells &= ~(1 << nb)
        if cells >> p & 1:
            if dest is not None and dest - p in (-w, w, 1, -1):
                m = (-w, w, 1, -1).index(dest - p)
            else:
                m = 4
        else:
            for m, d in enumerate((-w, w, 1, -1)):
                if cells >> (p - d) & 1:
                    p -= d
                    break
        path.append(m)
    out = []
    for a in reversed(path):
        s = k.moves[s][a]
        out.append((a, s))
    return tuple(out), k.dist[dest][s] if dest is not None else 0


@lru_cache(65536)
def _segment(k, a, b, x, y, rx, ry):
    """Advance to the next interaction, avoiding swaps and vertex collisions."""
    A, B = _route(k, a, x, rx), _route(k, b, y, ry)
    m = min(len(A), len(B))
    if not k.bridge:
        p, q = a >> 2, b >> 2
        for i in range(m):
            u, v = A[i][1] >> 2, B[i][1] >> 2
            if u == v or (u == q and v == p):
                moves = []
                if len(A) < 32:
                    t, cost = _follow(k, b, y, a >> 2, A)
                    if t:
                        moves.append((len(A) * 2 + cost, A, t))
                if len(B) < 32:
                    t, cost = _follow(k, a, x, b >> 2, B)
                    if t:
                        moves.append((len(B) * 2 + cost, t, B))
                if not moves:
                    return None
                _, A, B = min(moves, key=lambda p: p[0])
                m = len(A)
                break
            p, q = u, v
    return (tuple((A[i][0], B[i][0]) for i in range(m)), A[m - 1][1], B[m - 1][1])


@lru_cache(8192)
def _relay(k, pos, target):
    if k.bridge or k.ring:
        return None
    best = k.dist[target][pos]
    via = None
    for c in k.counters:
        reach = k.dist[c].get(pos)
        if reach is None:
            continue
        cost = reach + k.link[c, target]
        if cost < best:
            best, via = cost, c
    return via


@lru_cache(65536)
def _choices(k, state):
    s, t, a, b, pots, items = state
    open_ = [p for p, v in zip(k.pots, pots) if v > 20]
    cooking = [(p, v) for p, v in zip(k.pots, pots) if v <= 20]
    stock = dict(items)
    supply = [v for _, v in items]
    plates = supply.count(5) + (a == 5) + (b == 5)
    onions = supply.count(3) + (a == 3) + (b == 3)
    need = sum(v - 20 for v in pots if v > 20)
    handoff = bool(k.bridge)
    waiting = []
    if handoff:
        fs = s if s in k.feed else t
        waiting = sorted(
            (p for p in k.bridge if p not in stock),
            key=lambda p: k.dist[p][fs] + 1.18 * k.relay[p],
        )[:2]

    def work(pos, inv, other):
        if pos in k.feed:
            if inv != 1:
                return [(p, 0) for p in waiting]
            out = []
            if onions < 3 and (len(waiting) > 1 or plates or not cooking):
                out.extend((p, 0) for p in k.onions)
            if plates < 1 and (cooking or need - onions <= 3):
                out.extend((p, 0) for p in k.plates)
            return out if waiting else []
        if inv == 9:
            return [(p, 0) for p in k.goals if pos in k.dist[p]]
        if inv == 5 and cooking:
            return [(p, v) for p, v in cooking]
        if inv == 3 and open_:
            return [(p, 0) for p in open_]
        if inv in (3, 5):
            if not handoff and inv == 3 and other in (1, 5):
                return [(p, 30) for p, v in cooking]
            if not handoff and inv == 5 and other in (1, 3):
                return [(p, 30) for p, v in zip(k.pots, pots) if v == 21]
            nearby = [c for c in k.counters if c not in stock and pos in k.dist[c]]
            return [(min(nearby, key=lambda c: k.dist[c][pos]), 0)] if nearby else []
        out = [
            (c, 0)
            for c, v in items
            if pos in k.dist[c]
            and (v == 9 or (v == 3 and open_) or (v == 5 and cooking))
        ]
        if handoff:
            if other == 3 and open_ or other == 5 and cooking:
                out.extend((p, 30) for p in waiting[:1])
        else:
            if open_ or (
                cooking and (other == 5 or (other == 1 and len(cooking) == 1))
            ):
                out.extend((p, 0) for p in k.onions if pos in k.dist[p])
            if len(cooking) > plates or (21 in pots and not plates):
                out.extend((p, 0) for p in k.plates if pos in k.dist[p])
        return out

    A, B = work(s, a, b) or [(None, 0)], work(t, b, a) or [(None, 0)]
    children = []
    if not handoff and a == b == 3 and need == 1:
        A.extend([(p, 30) for p, _ in cooking] or [(None, 0)])
        B.extend([(p, 30) for p, _ in cooking] or [(None, 0)])
    if not handoff and not k.ring and (a == 1) != (b == 1):
        pos, other, targets = (s, t, A) if a != 1 else (t, s, B)
        for target, _ in targets:
            if target is None or target in k.counters:
                continue
            dest = _relay(k, pos, target)
            if dest is None or dest in stock or other not in k.dist[dest]:
                continue
            m = max(k.dist[dest][pos], k.dist[dest][other])
            if m + k.link[dest, target] > k.dist[target][pos] + 1:
                continue
            left = _route(k, s, dest, m - 1)
            right = _route(k, t, dest, m - 1)
            u, v = s, t
            for (_, X), (_, Y) in zip(left, right):
                if X >> 2 == Y >> 2 or (X >> 2 == v >> 2 and Y >> 2 == u >> 2):
                    break
                u, v = X, Y
            else:
                moves = tuple((l[0], r[0]) for l, r in zip(left, right))
                if b != 1:
                    moves += ((5, 4),)
                    m += 1
                timers = tuple(max(0, z - m) if z <= 20 else z for z in pots)
                children.append(((u, v, b, a, timers, items), 0, moves))
    for x, rx in A:
        for y, ry in B:
            if (x is not None and s not in k.dist[x]) or (
                y is not None and t not in k.dist[y]
            ):
                continue
            if rx == ry == 30:
                continue
            if x is None and y is None or x == y and x in stock:
                continue
            if x in k.plates and y in k.plates and len(cooking) < 2:
                continue
            if (
                x in k.pots
                and x == y
                and (
                    (a == 5 and b == 5) or (a == b == 3 and pots[k.pots.index(x)] == 21)
                )
            ):
                continue
            if handoff and ry == 30 and x == y and s in k.feed:
                # The second cook can collect an item on the tick it is passed.
                ry = k.dist[x][s] - 1
            segment = _segment(k, s, t, x, y, rx, ry)
            if segment is None:
                continue
            moves, u, v = segment
            m = len(moves)
            timers = tuple(max(0, z - m + 1) if z <= 20 else z for z in pots)
            # An interacting agent's pose is unchanged on the last action.
            # Positions were advanced by the collision-free route segment.
            nxt, delivery = step(
                k, (u, v, a, b, timers, items), *(5 if z == 5 else 4 for z in moves[-1])
            )
            if nxt[2:4] == (a, b):
                continue
            children.append((nxt, delivery, moves))
    return children


@lru_cache(8192)
def _approach(k, p, i):
    goals = k.onions + k.plates if i == 1 else k.goals if i == 9 else k.pots
    if p in k.feed and i != 1:
        goals = k.bridge
    elif k.bridge and p not in k.feed and i == 1:
        goals = k.bridge
    return min(k.dist[c].get(p, 100) for c in goals)


@lru_cache(65536)
def _progress(k, state, option):
    threshold, bias, partial = PROFILES[option]
    s, t, a, b, pots, items = state
    v = 0.0
    for n, pot in zip(pots, k.pots):
        v += 2 * (23 - n) if n > 20 else 6.4 + (20 - n) * 0.025
        if 20 < n < 23:
            v += 0.016 * partial * (22 - n) - 0.025 * bias * k.pot_cost[pot]
    for p, i in ((s, a), (t, b)):
        v += {1: 0, 3: 1, 5: 1, 9: 8}[i]
        if i == 5:
            v += 0.01 * (threshold - 9)
        v -= 0.055 * _approach(k, p, i)
    for _, item in items:
        v += (0.7 if k.bridge else 1.15) if item != 9 else 7.9
    return v


@lru_cache(65536)
def _deadline(k, state, remaining):
    s, t, a, b, pots, items = state
    score = 0.0
    for v, p in zip(pots, k.pots):
        finish = min(k.link[p, g] for g in k.goals)
        if v > 20:
            if 20 + finish + (v - 21) * 3 > remaining:
                score -= (23 - v) * 2
        else:
            margin = remaining - finish - v - 1
            if margin < 0:
                score -= 6
            else:
                score += 0.1 * min(7, margin)
    for u, h in ((s, a), (t, b)):
        if h == 3 and remaining < 25:
            score -= 1
        elif h == 9:
            score += 1.5 - 0.25 * min(k.dist[g].get(u, 20) for g in k.goals)
    return score


@lru_cache(1)
def _graph(k, option):
    # The indexed transitions below depend only on geometry and option.
    # No scores, prefixes or traversal status are shared across searches.
    return {}, [], []


def _expand(k, index, option, graph):
    ids, states, edges = graph
    result = []
    for state, delivered, moves in _choices(k, states[index]):
        child = ids.get(state)
        if child is None:
            child = ids[state] = len(states)
            states.append(state)
            edges.append(None)
        result.append(
            (child, delivered, moves, len(moves), _progress(k, state, option))
        )
    edges[index] = tuple(result)
    return edges[index]


def _plan(k, state, horizon, option, width, weight=1.0):
    # Compare nodes at interaction boundaries, in estimated joint steps.
    eta = max(18, min(40, min(k.pot_cost.values()) * 3.6 + 7))
    if k.bridge:
        eta *= 1.25
    coefficient = eta / 9 * weight
    graph = _graph(k, option)
    ids, states, edges = graph
    if state not in ids:
        ids[state] = len(states)
        states.append(state)
        edges.append(None)
    beam = [(ids[state], 0, 0, None)]
    best = (0, 0, None)
    visited = defaultdict(dict)
    for _ in range(220):
        candidates = {}
        for prev, t, n, prefix in beam:
            choices = edges[prev]
            if choices is None:
                choices = _expand(k, prev, option, graph)
            for nxt, delivered, moves, duration, progress in choices:
                end = t + duration
                count = n + delivered
                if end > horizon:
                    continue
                seen = visited[count]
                if end >= seen.get(nxt, 1000):
                    continue
                seen[nxt] = end
                quality = coefficient * (count * 9 + progress) - end
                if horizon - end < 34:
                    quality += coefficient * _deadline(k, states[nxt], horizon - end)
                if delivered and (count, -end) > best[:2]:
                    best = count, -end, (prefix, moves)
                if nxt not in candidates or quality > candidates[nxt][0]:
                    candidates[nxt] = quality, (nxt, end, count, (prefix, moves))
        if not candidates:
            break
        ranked = sorted(candidates.values(), key=itemgetter(0), reverse=True)
        beam = [entry[1] for entry in ranked[:width]]
    node = best[-1]
    parts = []
    while node is not None:
        node, part = node
        parts.append(part)
    return best[:2], tuple(action for part in reversed(parts) for action in part)


@lru_cache(256)
def solve(k, state, horizon, option):
    # Scheduling with different time penalties favours either a long, parallel
    # production line or a quick delivery. Compare only realized orders.
    if k.bridge:
        # More exchange slots increase branching and the number of distinct
        # inventory arrangements. Cap search in proportion to that overhead.
        width = min(40, 1100 // len(k.bridge) ** 2)
        return _plan(k, state, horizon, option, width, 0.86)[1]
    slow = _plan(k, state, horizon, option, 64, 1.04)
    fast = _plan(k, state, horizon, option, 42, 0.87)
    quick = _plan(k, state, horizon, option, 22, 0.63)
    return max(slow, fast, quick, key=lambda x: x[0])[1]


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
