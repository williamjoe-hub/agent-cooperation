"""Deterministic skill initiation with joint collision-free path finding."""

from functools import lru_cache
from heapq import heappush, heappop

import numpy as np


def load_library(path):
    library = {}
    with np.load(path, allow_pickle=False) as f:
        for i in range(len(f.files) // 4):
            grid = tuple(map(tuple, f[f"board{i}"].tolist()))
            entries = []
            for pose, orders, path in zip(
                f[f"poses{i}"].tolist(),
                f[f"orders{i}"].tolist(),
                f[f"move{i}"].tolist(),
            ):
                reward = tuple(x for x in orders if x != 999)
                moves = tuple(divmod(a, 6) for a in path[: reward[-1]])
                # If the first non-wait command is a movement then the
                # orientation on arrival has no effect on the continuation.
                targets = tuple(
                    pose[j]
                    if next((a[j] for a in moves if a[j] != 4), 4) == 5
                    else -(pose[j] // 4)
                    for j in (0, 1)
                )
                entries.append((targets, reward, moves))
            library[grid] = tuple(entries)
    return library


@lru_cache(64)
def reverse(k):
    rev = {s: [] for s in k.moves}
    for s, row in k.moves.items():
        for t in row[:4]:
            rev[t].append(s)
    return rev


@lru_cache(1024)
def distance(k, p):
    q = [p] if p >= 0 else list(range(-4 * p, -4 * p + 4))
    d = dict.fromkeys(q, 0)
    rev = reverse(k)
    for t in q:
        for s in rev[t]:
            if s not in d:
                d[s] = d[t] + 1
                q.append(s)
    return d


def route(k, starts, goals, limit):
    left, right = [distance(k, p) for p in goals]
    queue = [(0, 0, starts)]
    parent = {starts: None}
    costs = {starts: 0}
    while queue:
        _, minus, pair = heappop(queue)
        d = -minus
        if d > costs[pair]:
            continue
        u, v = pair
        if left[u] == right[v] == 0:
            path = []
            while parent[pair] is not None:
                pair, ab = parent[pair]
                path.append(ab)
            return tuple(reversed(path))
        nd = d + 1
        if nd > limit:
            continue
        for a, x in enumerate(k.moves[u][:5]):
            if nd + left[x] > limit:
                continue
            for b, y in enumerate(k.moves[v][:5]):
                if x // 4 == y // 4 or (x // 4 == v // 4 and y // 4 == u // 4):
                    continue
                estimate = nd + max(left[x], right[y])
                nex = x, y
                if estimate <= limit and costs.get(nex, 1000) > nd:
                    costs[nex] = nd
                    parent[nex] = (pair, (a, b))
                    heappush(queue, (estimate, -nd, nex))
    return None


def connect(k, z, entries, remaining=400):
    starts = z[:2]
    candidates = []

    def score(ds, d):
        hit = [v + d for v in ds if v + d <= remaining]
        return (len(hit), -sum(hit), -d)

    for target, ds, moves in entries:
        d = max(distance(k, p).get(s, 500) for s, p in zip(starts, target))
        if d < remaining:
            candidates.append((score(ds, d), target, ds, moves))
    best = (0, 0, 0)
    result = None
    used = {}
    for bound, target, ds, moves in sorted(candidates, reverse=True):
        if bound <= best:
            break
        if target not in used:
            used[target] = route(k, starts, target, -bound[-1] + 4)
        prefix = used[target]
        if prefix is None:
            continue
        value = score(ds, len(prefix))
        if value > best:
            best = value
            result = prefix + moves
    return result
