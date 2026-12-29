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
        if mode == 'buffer':
            soup = [(c, h) for _, c, h, *_ in direct if h == 3]
            result['buffer_ret'] = sites(o + s + soup[:1])
    return result

