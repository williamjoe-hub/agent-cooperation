"""Preserve the opening beam objective, event order and tie breaks."""
from functools import lru_cache
from operator import itemgetter
from team import _graph, _expand, _deadline, _choices


def _plan(k, state, horizon, option, width, weight=1.0, start=0):
    eta = max(18, min(40, min(k.pot_cost.values()) * 3.6 + 7))
    if k.bridge:
        eta *= 1.25
    coefficient = eta / 9 * weight
    graph = _graph(k, option)
    ids, states, edges = graph
    initial = ids.get(state)
    if initial is None:
        initial = ids[state] = len(states)
        states.append(state)
        edges.append(None)
    beam = [(0, initial, start, 0, None, None)]
    total = last = 0
    best = None
    late = horizon - 34
    visited = [[1000] * (len(states) + 64)]
    if start:
        visited[0][initial] = start
    get_quality = itemgetter(0)
    for _ in range(220 - int(start > 0)):
        candidates = {}
        for parent in beam:
            _, prev, t, n, _, _ = parent
            choices = edges[prev]
            if choices is None:
                choices = _expand(k, prev, option, graph)
            for nxt, delivered, moves, duration, progress in choices:
                end = t + duration
                if end > horizon:
                    continue
                count = n + delivered
                while count >= len(visited):
                    visited.append([1000] * (len(states) + 64))
                seen = visited[count]
                if nxt >= len(seen):
                    seen.extend([1000] * (nxt - len(seen) + 256))
                elif end >= seen[nxt]:
                    continue
                seen[nxt] = end
                quality = coefficient * (count * 9 + progress) - end
                if end > late:
                    quality += coefficient * _deadline(k, states[nxt], horizon - end)
                if delivered and (count > total or (count == total and end < last)):
                    total, last, best = count, end, (parent, moves)
                old = candidates.get(nxt)
                if old is None or quality > old[0]:
                    candidates[nxt] = (quality, nxt, end, count, parent, moves)
        if not candidates:
            break
        beam = sorted(candidates.values(), key=get_quality, reverse=True)[:width]
    if not best:
        return (0, 0), ()
    node, tail = best
    parts = [tail]
    while node[4] is not None:
        parts.append(node[5])
        node = node[4]
    return (total, -last), tuple(a for part in reversed(parts) for a in part)


@lru_cache(256)
def _opening(k, state, horizon, option, start):
    if k.bridge:
        width = min(40, 1100 // len(k.bridge) ** 2)
        return _plan(k, state, horizon, option, width, 0.86, start)[1]
    slow = _plan(k, state, horizon, option, 64, 1.04, start)
    fast = _plan(k, state, horizon, option, 42, 0.87, start)
    quick = _plan(k, state, horizon, option, 22, 0.63, start)
    return max(slow, fast, quick, key=itemgetter(0))[1]


@lru_cache(256)
def solve(k, state, horizon, option):
    # If the first interaction has a single outcome, all three profiles have
    # the same frontier there. Keep absolute time and the visited-state seed.
    choices = _choices(k, state)
    if len(choices) == 1:
        u, reward, path = choices[0]
        if not reward and 0 < len(path) < horizon:
            rest = _opening(k, u, horizon, option, len(path))
            return path + rest if rest else ()
    return _opening(k, state, horizon, option, 0)

