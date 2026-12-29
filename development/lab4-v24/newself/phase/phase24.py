"""Build the same interaction graphs, starting expensive searches one tick earlier."""
from functools import lru_cache
from heapq import heappop, heappush
import numpy as np
import branch15
import joint11
import replan14
import transfer8
import work_self
from early24 import Team as Prior
from dynamics import encode
from pair22 import area, eligible
from transpose10 import transform
from swarmteam import _potential

SOLVERS = (joint11, work_self, replan14, branch15)
STAGES = {6: (0, 0, 17500), 8: (0, 1, 17500), 10: (0, -1, 16300),
          12: (1, 1, 11900), 14: (2, 4, 14400), 16: (3, 5, 10800)}


def expand(k, solver, mode, cap, state):
    C, eta, gamma, ids, ptr, pending, seen, frontier = state
    edges = SOLVERS[solver].edges
    scale = .98 if solver < 2 else 1.
    while frontier and len(ids) < cap:
        _, t, orders, z = heappop(frontier)
        i = ids[z] = len(ids)
        ptr.append(len(pending))
        used = set()
        for nxt, n, path in edges(k, z, mode):
            x, y = C[nxt[0]], C[nxt[1]]
            flip = x > y
            child = (y, x, nxt[3], nxt[2], nxt[4], nxt[5]) if flip else (x, y) + nxt[2:]
            if child in used:
                continue
            used.add(child)
            if child not in seen:
                seen.add(child)
                h, count = t + len(path), orders + n
                rank = h * scale - eta * (count + _potential(k, child, 2, 0) / 9) * gamma
                heappush(frontier, (rank, h, count, child))
            pending.append((i, child, n, path, flip))
        if not used:
            pending.append((i, z, 0, (), False))


@lru_cache(maxsize=1)
def prefix(k, solver, mode, cap):
    contact = joint11.options(k)[mode][1] if solver == 0 and mode >= 0 else -1
    C = joint11.canon(k, contact)
    if solver == 3:
        nodes = branch15.starts(k, C)
        eta = min(35, max(19, 3.1 * min(k.pot_cost.values()) + 7))
        gamma = .95
    else:
        source = next(iter(k.dist[k.onions[0]]))
        floor = dict.fromkeys(C[s] for s in k.dist[k.onions[0]] if s // 4 != source // 4)
        nodes = sorted((source, s, 1, 1, (23, 23), ()) for s in floor)
        eta = min(39, max(19, 3.7 * min(k.pot_cost.values()) + 6))
        gamma = (.97 if mode != 4 else 1.03) if solver == 2 else (.92 if mode < 0 else .82)
    state = (C, eta, gamma, {}, [], [], set(nodes), [(-100, 0, 0, u) for u in nodes])
    expand(k, solver, mode, cap * (62 if solver == 3 else 57) // 100, state)
    return state


class Policy(list):
    pass


def solve(ptr, targets, links, n, rounds, doubles=False):
    first = np.asarray(ptr)
    src, dst, r, d = np.asarray(targets, dtype=np.int32).T.copy()
    end = len(first)
    served = r != 0
    target = dst[served]
    twice = r[served] == 2
    both = doubles and twice.any()
    index = np.arange(len(links), dtype=np.int32)
    times = [np.zeros(n, dtype=np.int32)]
    choice = Policy([None])
    choice.ptr = ptr
    for meal in range(1, 32):
        T = np.full(n, 10000, np.int32)
        stop = times[-1][target]
        if meal > 1 and both:
            stop[twice] = times[-2][target[twice]]
        for _ in range(rounds):
            u = T[dst]
            u[served] = stop
            u += d
            new = np.minimum.reduceat(u, first)
            if not (new < T[:end]).any():
                break
            np.minimum(new, T[:end], out=T[:end])
        if T.min() > 400:
            break
        times.append(T)
        choice.append(np.minimum.reduceat(np.where(u == T[src], index, 999999), first))
    return times, choice, end


def finish(k, solver, mode, cap):
    # The cached prefix contains only a deterministic search on this layout.
    # Independent suffixes leave the prefix unchanged even after a cache miss.
    C, eta, gamma, ids, ptr, pending, seen, frontier = prefix(k, solver, mode, cap)
    state = (C, eta, gamma, ids.copy(), ptr.copy(), pending.copy(), seen.copy(), frontier.copy())
    expand(k, solver, mode, cap, state)
    ids, ptr, pending = state[3:6]
    end = len(ids)
    links, targets, missing = [], [], {}
    for i, z, n, path, flip in pending:
        j = ids.get(z, end)
        if j == end:
            missing[len(links)] = z
        links.append((j, n, path, flip))
        targets.append((i, j, n, len(path) or 900))
    times, choice, end = solve(ptr, targets, links, end + 1, 23)
    choice.missing = missing
    return ids, links, times, choice, end


def broaden(k, cap, relay, state):
    ids, nodes, links, ptr, targets = state
    canon = transfer8.geometry(k)
    i = len(ptr)
    while i < cap and i < len(nodes):
        ptr.append(len(links))
        used = set()
        for nxt, n, path in transfer8.edges(k, nodes[i], relay):
            if nxt in used:
                continue
            used.add(nxt)
            child = (canon[nxt[0]], canon[nxt[1]]) + nxt[2:]
            j = ids.get(child)
            if j is None:
                j = ids[child] = len(nodes)
                nodes.append(child)
            links.append((j, n, path))
            targets.append((i, j, n, len(path)))
        if not used:
            links.append((i, 0, ()))
            targets.append((i, i, 0, 900))
        i += 1


@lru_cache(maxsize=1)
def wave(k, cap, relay):
    canon = transfer8.geometry(k)
    poses = k.dist[k.onions[0]]
    source = next(iter(poses))
    seen = {source // 4}
    nodes = []
    for q in poses:
        if q // 4 not in seen:
            seen.add(q // 4)
            nodes.append((canon[source], canon[q], 1, 1, (23, 23), ()))
    ids = {z: i for i, z in enumerate(nodes)}
    state = (ids, nodes, [], [], [])
    broaden(k, cap * 57 // 100, relay, state)
    return state


def transfer(k, cap, relay):
    state = tuple(row.copy() for row in wave(k, cap, relay))
    broaden(k, cap, relay, state)
    ids, nodes, links, ptr, targets = state
    return ids, links, *solve(ptr, targets, links, len(nodes), 16, True)


def needed(k, solver, mode):
    if solver == 0:
        menu = joint11.options(k)
        return (bool(menu) and menu[0][2] and
                (mode < 0 or len(menu) > mode and menu[mode][0] >= 1 and menu[mode][2]))
    return solver != 2 or area(k) in (1, 3)


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        if (4 <= t <= 16 and not t % 2 and self.k is not None and self.start == 0
                and t < len(self.actions) and eligible(self.k)):
            if t == 4:
                other = transform(self.k, encode(self.k, obs), t, False)[0]
                wave(other, 19300, True)
            else:
                args = STAGES[t]
                if needed(self.k, args[0], args[1]):
                    prefix(self.k, *args)
        return super().pair(obs)
