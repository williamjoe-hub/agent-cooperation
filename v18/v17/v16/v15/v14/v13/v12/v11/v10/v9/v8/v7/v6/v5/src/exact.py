"""Supplementary cooperative routes obtained by minimum-time backups on an interaction graph.

Only the board determines the capped graph. Fresh starts link to it with a
short forward search. Re-simulation rejects incomplete or inferior routes.
"""

from core import Controller, kitchen
from dynamics import encode, decode, step
from functools import lru_cache
from team import _choices
from swarmteam import utility, solve as v4
import numpy as np


@lru_cache(3)
def records(k, cap):
    onion = k.onions[0]
    src = next(iter(k.dist[onion]))
    poses = [p for p in k.dist[onion] if p // 4 != src // 4]
    seen = set()
    roots = []
    for p in poses:
        if p // 4 in seen:
            continue
        seen.add(p // 4)
        roots.append((src, p, 1, 1, (23, 23), ()))
    nodes = roots.copy()
    ids = {x: i for i, x in enumerate(nodes)}
    edges = []
    idx = [0]
    keys = []
    for i, z in enumerate(nodes):
        if i >= cap:
            break
        for v, r, path in _choices(k, z):
            j = ids.get(v)
            if j is None:
                j = ids[v] = len(nodes)
                nodes.append(v)
            edges.append((j, r, path))
            keys.append((i, j, r, len(path)))
        if len(edges) == idx[-1]:
            edges.append((i, 0, ()))
            keys.append((i, i, 0, 99))
        idx.append(len(edges))
    # For each required number of meals, compute the earliest achievable tick.
    first = np.asarray(idx[:-1])
    srcs, dst, r, d = np.asarray(keys).T
    end = len(first)
    n = len(nodes)
    mask = r != 0
    inf = 10000
    times = [np.zeros(n, dtype=np.int32)]
    decisions = [None]
    for meal in range(1, 31):
        T = np.full(n, inf, dtype=np.int32)
        stop = times[-1][dst[mask]]
        if meal >= 2 and (r == 2).any():
            stop[r[mask] == 2] = times[-2][dst[r == 2]]
        for _ in range(18):
            u = T[dst]
            u[mask] = stop
            u = u + d
            f = np.minimum.reduceat(u, first)
            if not (f < T[:end]).any():
                break
            T[:end] = np.minimum(f, T[:end])
        if T.min() > 400 or min(T[: len(roots)]) > 470:
            break
        times.append(T)
        decisions.append(
            np.minimum.reduceat(
                np.where(u == T[srcs], np.arange(len(edges)), inf * 100), first
            )
        )

    return ids, edges, times, decisions, end


def bonus(k, z, opt, w=8800):
    if k.bridge or k.feed or len(k.pots) != 2:
        return ()
    ids, edges, times, decisions, end = records(k, int(w))
    best = (0, 0, None)
    seen = {z: 0}
    frontier = [(z, (), 0)]
    for state, actions, old in frontier:
        i = ids.get(state)
        if i is not None and i < end:
            for n in range(len(times) - 1, max(0, best[0] - old - 1), -1):
                arrival = len(actions) + int(times[n][i])
                if arrival <= 400 and (n + old, -arrival) > best[:2]:
                    best = (n + old, -arrival, (actions, n, i))
                    break
            continue
        if len(frontier) > 450 or len(actions) > 50:
            continue
        for t, d, p in _choices(k, state):
            if len(actions) + len(p) < seen.get(t, 999):
                seen[t] = len(actions) + len(p)
                frontier.append((t, actions + p, old + d))
    if best[-1] is None:
        return ()
    acts, n, i = best[-1]
    out = list(acts)
    while n > 0 and i < end and len(out) < 400:
        ptr = decisions[n][i]
        if ptr >= len(edges):
            return ()
        i, reward, path = edges[ptr]
        if not path:
            return ()
        out.extend(path)
        n -= reward
    return tuple(out[:400])


@lru_cache(256)
def solve(k, state, horizon, option):
    base = v4(k, state, horizon, option)
    if (
        horizon != 400
        or len(k.pots) != 2
        or k.feed
        or k.bridge
        or state[2:] != (1, 1, (23, 23), ())
    ):
        return base
    if any(
        len(k.dist[c]) != len(k.moves)
        for c in k.onions + k.pots + k.plates + k.goals + k.counters
    ):
        return base
    extra = bonus(k, state, option)
    if not extra or utility(k, state, extra)[0] <= utility(k, state, base)[0]:
        return base

    # Both paths can terminate with time to spare. Score the same fallback
    # the original Team would have used, and preserve the baseline in ties.
    def full(path):
        z = state
        ctrl = Controller(option, True, True, 0)
        orders = 0
        for t in range(400):
            a, b = path[t] if t < len(path) else ctrl.pair(decode(k, z, t))
            z, n = step(k, z, a, b)
            orders += n
        return orders

    return extra if full(extra) > full(base) else base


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
        t = obs["step"] - self.start
        if t < len(self.actions):
            return list(self.actions[t])
        return self.backup.pair(obs)
