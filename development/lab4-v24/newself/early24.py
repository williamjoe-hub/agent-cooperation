"""Preserve the opening beam objective, event order and tie breaks."""
from functools import lru_cache
from operator import itemgetter
from team import _graph, _expand, _deadline, _choices


@lru_cache(512)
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
    visited = [{} for _ in range(5 + len(k.pots) * (2 + horizon // 20))]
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
                seen = visited[count]
                if end >= seen.get(nxt, 1000):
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

from core import kitchen
from dynamics import encode
from pair22 import Team as Prior
from swarmteam import dynamic, utility
from transfer8 import eligible, realized, proposal
from exact import bonus


@lru_cache(256)
def branches(k, z, opt):
    entry = dynamic(k, z, opt)
    extra = bonus(k, z, opt)
    return entry, utility(k, z, entry), extra, utility(k, z, extra)


@lru_cache(256)
def choose_path(k, z, opt):
    entry, score, extra, (n, _) = branches(k, z, opt)
    ordinary = solve(k, z, 400, opt)
    value = utility(k, z, ordinary)
    if score > value:
        ordinary, value = entry, score
    if n > value[0] and realized(k, z, extra, 400, opt) > realized(k, z, ordinary, 400, opt):
        return extra
    return ordinary


@lru_cache(256)
def common(k, z, opt):
    choices = _choices(k, z)
    if len(choices) != 1 or len(choices[0][2]) < 2:
        return None
    u, _, first = choices[0]
    entry, score, extra, (n, _) = branches(k, z, opt)
    if not score[0]:
        return None
    lower = max(n, score[0])
    if entry[:2] == first[:2]:
        return first[:2], lower
    if n > score[0]:
        a = realized(k, z, entry, 400, opt)
        if n > a or realized(k, z, extra, 400, opt) > a:
            return first[:2], lower
    # A successful narrow beam proves that the best ordinary schedule
    # beats or ties the alternative entry. All ordinary beams begin with
    # the same interaction, and so does the exact event table.
    for width, w in ((22, .63), (42, .87)):
        v, _ = _plan(k, u, 400, opt, width, w, len(first))
        if v >= score:
            return first[:2], max(lower, v[0])
    return None


@lru_cache(256)
def next_at_one(k, z):
    return proposal(k, z, 399, True)


@lru_cache(256)
def resolve(k, first, second, opt):
    path = choose_path(k, first, opt)
    q = next_at_one(k, second)
    if q and realized(k, second, q, 399, opt) > realized(k, second, path[1:], 399, opt):
        path = path[:1] + q
    return path


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        if t == 0 and self.k is None:
            k = kitchen(obs)
            z = encode(k, obs)
            if eligible(k) and z[2:] == (1, 1, (23, 23), ()):
                self.k, self.start, self.enabled = k, 0, True
                opening = common(k, z, self.option)
                if opening is not None:
                    first, lower = opening
                    self.pending = z, lower, None
                    self.actions = first
                    return list(first[0])
                self.actions = choose_path(k, z, self.option)
                return super().pair(obs)
        if t in (1, 2) and getattr(self, 'pending', None):
            first, lower, second = self.pending
            if t == 1:
                second = encode(self.k, obs)
                q = next_at_one(self.k, second)
                if not q or q[0] == self.actions[1] or realized(self.k, second, q, 399, self.option) <= lower:
                    self.pending = first, lower, second
                    return list(self.actions[1])
            self.actions = resolve(self.k, first, second, self.option)
            self.pending = None
            return list(self.actions[t])
        return super().pair(obs)

