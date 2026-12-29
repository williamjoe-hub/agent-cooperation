"""Select counter transfers by the loaded and empty routes they can replace.

A pair of routes is evaluated both as one direct round trip and after a
handoff. Different rankings favor a balanced pair, a short return to the
next job, or a fast bottleneck side. The exact two-cook planner checks the
best sites before either cook commits to a changed continuation.
"""
from functools import lru_cache

from dynamics import encode
from pick2 import propose
from slope25 import Team as Legacy, start
from sparse26 import Flow
from stock25 import choices


def sites(arms):
    masks = {}
    for counter, item in arms:
        masks[counter] = masks.get(counter, 0) | (1 << item)
    return tuple(sorted(masks.items()))


def materials(k):
    return (1, k.onions, k.pots), (2, k.plates, k.pots), (3, k.pots, k.goals)


def collection(k, direct):
    by_kind = {h: [(c, h) for _, c, i, *_ in direct if i == h] for h in (1, 2, 3)}
    grouped = {'oos': sites(by_kind[1][:2] + by_kind[3][:1])}
    for h, src, dst in materials(k):
        arms = []
        for o in src:
            for p in dst:
                candidates = []
                for c in k.counters:
                    u = k.link[o, c]
                    v = k.link[c, p]
                    cost = u + v + 0.30 * (u if h == 3 else v) + 0.1 * abs(u - v)
                    candidates.append((cost, c))
                if candidates:
                    arms.append((min(candidates)[1], h))
        extra = 3 if h == 1 else 1
        grouped['reach' + '.ops'[h]] = sites(arms + by_kind[extra][:1])
    return grouped


def proposals(k, direct):
    faces = {c: [s for s, d in k.dist[c].items() if d == 1] for c in k.counters}
    sources = k.onions + k.plates
    costs = {}
    for h, src, dst in materials(k):
        for a in src:
            for b in dst:
                pot = a if h == 3 else b
                for c, points in faces.items():
                    if not points:
                        continue
                    for other in k.pots + k.goals:
                        idle = min(k.link[other, p] for p in sources)
                        for nxt in sources:
                            u, s = min((k.dist[a][s] + k.dist[nxt][s], s) for s in points)
                            v, t = min((k.dist[other][t] + k.dist[b][t], t) for t in points)
                            approach = k.dist[a][s] + k.dist[b][t]
                            empty = k.link[other, nxt]
                            base = u + v - k.link[a, b] - empty
                            feed = int(h == 1 and nxt in k.plates)
                            pair = (base + 0.4 * (empty - idle) + 0.12 * abs(u - v)
                                    + 0.24 * (u + v) + 0.25 * approach - 0.38 * feed)
                            buffer = k.dist[nxt][s] + k.dist[other][t] + 0.3 * (u + v) - 0.7 * feed
                            turn = max(u, v) + 0.1 * abs(u - v) + 0.28 * approach - 0.9 * feed
                            for label, score in (('pair', pair), ('buffer', buffer), ('turn', turn)):
                                key = label, h, pot, c
                                costs[key] = min(costs.get(key, 1000.0), score)
    result = {}
    for mode in ('pair', 'buffer', 'turn'):
        best = {}
        split = []
        for h in (1, 2, 3):
            rows = []
            for p in k.pots:
                ranked = [(costs[mode, h, p, c], c) for c in k.counters if (mode, h, p, c) in costs]
                if ranked:
                    rows.append(min(ranked))
                    if h == 1:
                        split.append((min(ranked)[1], h))
            best[h] = [(min(rows)[1], h)] if rows else []
        o, p, s = best[1], best[2], best[3]
        result[mode + '_ops'] = sites(o + p + s)
        if mode == 'turn':
            result['turn_oos'] = sites(split + s)
        else:
            result[mode + '_os'] = sites(o + s)
        if mode == 'pair':
            result['pair_oos'] = sites(split + s)
        if mode == 'buffer':
            soup = [(c, h) for _, c, h, *_ in direct if h == 3]
            result['buffer_ret'] = sites(o + s + soup[:1])
    return result


@lru_cache(16)
def programs(k):
    direct = choices(k)
    plans = collection(k, direct)
    plans.update(proposals(k, direct))
    base = k.onions + k.plates + k.pots + k.goals
    counts = {c: sum(d == 1 for d in k.dist[c].values()) for c in base + k.counters}
    size = sum(counts[c] for c in base)
    cost = len(k.floor) + size
    walls = [c for c in k.counters if counts[c] > 1]
    multi = not k.ring and len({c % k.w for c in walls}) >= 2
    selected = []
    used = {v for v, slots in propose(k) if slots >= len(v)}
    # Keep the total number of expanded states bounded on every board.
    maximum = 560000 if size >= 8 else 750000

    def add(name, limit=320000, food=2, dishes=2, early=23, slots=2):
        nonlocal maximum
        setting = plans.get(name)
        if not setting or setting in used or maximum < 120000:
            return
        if any(not counts[c] for c, _ in setting):
            return
        if cost + sum(counts[c] for c, h in setting) > 64:
            return
        used.add(setting)
        amount = min(maximum, limit)
        maximum -= amount
        selected.append((name, setting, amount, food, dishes, early, slots))

    if size >= 9:
        # A very open set of station faces multiplies the joint state count.
        # Permit only the two-shelf route when both pots have alternative sides.
        if size == 9 and multi and all(counts[p] > 1 for p in k.pots):
            add('pair_os', 495000)
        return tuple(selected)
    if multi:
        shared = sum(counts[p] > 1 for p in k.pots)
        if size >= 8:
            if not shared:
                add('oos', 560000)
            if counts[k.onions[0]] == 1:
                add('pair_ops', 510000)
            if shared == 2:
                add('pair_os', 495000)
            add('reacho', 560000, 3, 2, 23, 3)
            add('buffer_ops', 460000)
        else:
            add('pair_os', 255000)
            add('buffer_os', 210000)
            add('reachp', 310000)
            add('reachs', 290000)
    elif k.ring:
        add('reacho', 335000, 3, 2, 23, 3)
        add('pair_os', 285000)
    elif walls:
        add('buffer_os', 220000)
        add('turn_oos', 410000)
        add('turn_ops', 255000)
    else:
        add('buffer_ret', 330000)
        add('reacho', 260000)
    return tuple(selected[:3])


@lru_cache(1)
def schedule(k, i):
    _, setting, limit, food, dishes, early, slots = programs(k)[i]
    return Flow(k, setting, food, dishes, early, slots, 0, limit)


def period(settings):
    limit = settings[2]
    return (limit + 62999) // 63000 + (2 if limit <= 310000 else 3)


def advance(net, stage, rounds):
    # Absolute targets keep repeated calls by different cooks idempotent.
    if net.ready or net.failed:
        return
    if not net.closed:
        q = min((stage + 1) * 63000, net.cap) - len(net.rank)
        if q > 0:
            net.expand(q)
    if net.closed and not net.failed:
        if net.table is None:
            net.prepare()
        target = 31 if stage + 1 == rounds else max(1, 31 - 8 * (rounds - 1 - stage))
        if target > net.solved:
            net.solve(target - net.solved)


@lru_cache(16)
def first_plan(k):
    stations = k.onions + k.plates + k.pots + k.goals
    sizes = {c: sum(d == 1 for d in k.dist[c].values()) for c in stations + k.counters}
    faces = sum(sizes[c] for c in stations)
    if faces >= 8:
        # Leave the opening budget to the ordinary planner on high-degree maps.
        return None
    direct = choices(k)
    paths = proposals(k, direct)
    # Split ingredient deliveries by pot, retaining a complementary soup pass.
    entries = paths['pair_oos']
    cap = 228000
    if min(k.link[k.plates[0], p] for p in k.pots) >= 10:
        # Even the nearer plate round trip takes a whole cooking cycle.
        if len(entries) == 1:
            entries, cap = paths['pair_ops'], 400000
        else:
            entries, cap = collection(k, direct)['reachp'], 255000
    elif faces <= 6 and len(entries) == 2 and len(paths['pair_ops']) == 1:
        # The same slot can carry all three kinds of item when it is idle.
        c, mask = paths['pair_ops'][0]
        if c in dict(entries):
            entries = tuple((p, v | mask if p == c else v) for p, v in entries)
            cap = 352000
    if len(k.floor) + faces + sum(sizes[c] for c, _ in entries) > 64:
        return None
    if not entries or any(not sizes[c] for c, _ in entries):
        return None
    return entries, cap


@lru_cache(1)
def first_graph(k):
    cfg = first_plan(k)
    if cfg is None:
        return None
    entries, cap = cfg
    return Flow(k, entries, 2, 2, 23, 2, 0, cap)


def process(graph, t):
    """Advance the map-only opening search with a fixed per-turn budget."""
    if graph.ready or graph.failed:
        return
    if not graph.closed:
        target = min(graph.cap, (t - 2) * (graph.cap // 8 + 1))
        remaining = target - len(graph.rank)
        if remaining > 0:
            graph.expand(remaining)
    if graph.closed and not graph.failed:
        if graph.table is None:
            graph.prepare()
        target = 31 if t == 12 else max(1, (t - 9) * 8)
        if target > graph.solved:
            graph.solve(target - graph.solved)


class Team(Legacy):
    def pair(self, obs):
        t = obs['step']
        if t == 13 and getattr(self, 'future', None):
            first_graph.cache_clear()
        action = super().pair(obs)
        if not getattr(self, 'future', None):
            return action
        if 3 <= t <= 12:
            graph = first_graph(self.k)
            if graph is None:
                return action
            process(graph, t)
            if t == 12 and graph.ready and t < len(self.actions):
                old = self.actions[t:]
                new = graph.improve(encode(self.k, obs), old, 400 - t, self.option)
                if new is not old:
                    self.actions = self.actions[:t] + new
                    return list(self.actions[t])
        if t < 35:
            return action
        # Wait for both incumbent optimizations before allocating another graph.
        offset = t - start(self.k) - 18
        if offset < 0:
            return action
        for i, settings in enumerate(programs(self.k)):
            length = period(settings)
            if offset >= length:
                offset -= length
                continue
            net = schedule(self.k, i)
            advance(net, offset, length)
            if offset == length - 1 and net.ready and t < len(self.actions):
                old = self.actions[t:]
                new = net.improve(encode(self.k, obs), old, 400 - t, self.option)
                if new is not old:
                    self.actions = self.actions[:t] + new
                    return list(self.actions[t])
            return action
        if offset == 0:
            schedule.cache_clear()
        return action
