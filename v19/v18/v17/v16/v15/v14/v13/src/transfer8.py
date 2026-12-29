"""Finite-horizon planning for two cooks at interaction events."""

from functools import lru_cache
from team import _segment, _choices
from dynamics import step
import numpy as np
from team import _route
from exact import solve as primary, Team as Standard
from dynamics import encode, decode
from core import Controller


@lru_cache(3)
def geometry(k):
    # Any orientation is equivalent when there is no object to interact with.
    offsets = (-k.w, k.w, 1, -1)
    canon = {}
    cells = set(k.onions + k.plates + k.pots + k.goals)
    cells.update(c for c in k.counters if sum(d == 1 for d in k.dist[c].values()) > 1)
    for cell in k.floor:
        missing = [
            p
            for p in range(4 * cell, 4 * cell + 4)
            if cell + offsets[p % 4] not in cells
        ]
        for p in range(4 * cell, 4 * cell + 4):
            canon[p] = missing[0] if p in missing else p
    return canon


@lru_cache(16)
def walls(k):
    return tuple(c for c in k.counters if sum(d == 1 for d in k.dist[c].values()) >= 2)


@lru_cache(12500)
def trade(k, s, t, h):
    # Give up possession if both cooks can reach opposite sides of a shelf
    # before an immediate solo delivery, including a one-step pickup lag.
    direct = k.goals if h == 9 else k.pots
    best = []
    for c in walls(k):
        ds = k.dist[c]
        meet = max(ds[s], ds[t])
        if meet > 9:
            continue
        a, b = _route(k, s, c, meet - 1), _route(k, t, c, meet - 1)
        if a[-1][1] // 4 == b[-1][1] // 4:
            continue
        benefit = max(k.dist[p][s] - meet - k.dist[p][b[-1][1]] for p in direct)
        if benefit < -2:
            continue
        prev = s // 4, t // 4
        for (_, x), (_, y) in zip(a, b):
            q = x // 4, y // 4
            if q[0] == q[1] or q == prev[::-1]:
                break
            prev = q
        else:
            best.append(
                (benefit, -meet, x, y, tuple((u, v) for (u, _), (v, _) in zip(a, b)))
            )
    return sorted(best, reverse=True)[:1]


def swaps(k, z):
    s, t, a, b, pots, items = z
    if items or (a == 1) == (b == 1):
        return
    if a == 1:
        for _, d, x, y, p in trade(k, t, s, b):
            nextp = tuple(max(0, n + d - 1) if n <= 20 else n for n in pots)
            yield (y, x, b, 1, nextp, ()), 0, tuple((v, u) for u, v in p) + ((5, 4),)
    else:
        for _, d, x, y, p in trade(k, s, t, a):
            nextp = tuple(max(0, n + d) if n <= 20 else n for n in pots)
            yield (x, y, 1, a, nextp, ()), 0, p


def edges(k, z, relay):
    if relay:
        yield from swaps(k, z)
    s, t, a, b, pots, items = z
    for u, r, p in _choices(k, z):
        if not u[5]:
            yield u, r, p
    if items:
        return
    special = []
    if min(pots) <= 20:
        # Wait with an onion for an imminent pickup, even if another pot is open.
        def reach(pos, inv, peer):
            if inv == 1:
                out = [(k.onions[0], 0)]
                if peer != 5:
                    out.append((k.plates[0], 0))
                return out
            if inv == 3:
                return [(p, 0) if v > 20 else (p, 30) for p, v in zip(k.pots, pots)]
            if inv == 5:
                return [(p, v) for p, v in zip(k.pots, pots) if v <= 20]
            return [(k.goals[0], 0)]

        if a == 3 or b == 3 or a == b == 1 or min(pots) <= 5 and (a == 1 or b == 1):
            for x, rx in reach(s, a, b):
                for y, ry in reach(t, b, a):
                    if rx == ry == 30:
                        continue
                    if rx == 30 or ry == 30 or x == y == k.onions[0]:
                        if x == y and ry == 30 and a == 5:
                            ry = max(rx, k.dist[x][s] - 1)
                        special.append((x, y, rx, ry))
    if max(pots) == 22 and (a == 1 and b == 3 or b == 1 and a == 3):
        for p, v in zip(k.pots, pots):
            if v == 22:
                special.append(
                    (k.plates[0], p, 0, 0) if a == 1 else (p, k.plates[0], 0, 0)
                )
    for x, y, rx, ry in special:
        seg = _segment(k, s, t, x, y, rx, ry)
        if not seg:
            continue
        path, u, v = seg
        m = len(path)
        timers = tuple(max(0, r - m + 1) if r <= 20 else r for r in pots)
        nxt, inc = step(
            k, (u, v, a, b, timers, items), *(5 if h == 5 else 4 for h in path[-1])
        )
        if nxt[2:4] != (a, b):
            yield nxt, inc, path


@lru_cache(3)
def graph(k, cap, relay):
    canon = geometry(k)
    o = k.onions[0]
    src = next(iter(k.dist[o]))
    seen = set()
    nodes = []
    for q in k.dist[o]:
        if q // 4 != src // 4 and q // 4 not in seen:
            seen.add(q // 4)
            nodes.append((canon[src], canon[q], 1, 1, (23, 23), ()))
    ids = {z: i for i, z in enumerate(nodes)}
    targets = []
    ptr = []
    links = []
    for i, z in enumerate(nodes):
        if i >= cap:
            break
        ptr.append(len(links))
        used = set()
        for nxt, n, path in edges(k, z, relay):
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
        if ptr[-1] == len(links):
            links.append((i, 0, ()))
            targets.append((i, i, 0, 900))
    first = np.asarray(ptr)
    src, dst, r, d = np.asarray(targets, dtype=np.int32).T
    end = len(first)
    n = len(nodes)
    hints = r != 0
    twice = r == 2
    both = twice.any()
    index = np.arange(len(links), dtype=np.int32)
    times = [np.zeros(n, dtype=np.int32)]
    choice = [None]
    for meal in range(1, 32):
        T = np.full(n, 10000, np.int32)
        stop = times[-1][dst[hints]]
        if meal > 1 and both:
            stop[r[hints] == 2] = times[-2][dst[twice]]
        for _ in range(16):
            u = T[dst]
            u[hints] = stop
            u += d
            new = np.minimum.reduceat(u, first)
            if not (new < T[:end]).any():
                break
            T[:end] = np.minimum(new, T[:end])
        if T.min() > 400:
            break
        times.append(T)
        choice.append(np.minimum.reduceat(np.where(u == T[src], index, 999999), first))
    return ids, links, times, choice, end


def proposal(k, z, h, relay):
    if k.bridge:
        return ()
    ids, links, times, choice, end = graph(k, 19300 if relay else 15500, relay)
    canon = geometry(k)
    best = (0, 0, None)
    seen = {z: 0}
    frontier = [(z, (), 0)]
    for state, actions, n in frontier:
        child = (canon[state[0]], canon[state[1]]) + state[2:]
        i = ids.get(child)
        if i is not None and i < end:
            for j in range(len(times) - 1, max(0, best[0] - n - 1), -1):
                d = len(actions) + int(times[j][i])
                if d <= h and (j + n, -d) > best[:2]:
                    best = (j + n, -d, (actions, j, i))
                    break
            continue
        if len(frontier) > 300 or len(actions) > 49:
            continue
        for v, r, path in edges(k, state, relay):
            if len(actions) + len(path) < seen.get(v, 999):
                seen[v] = len(actions) + len(path)
                frontier.append((v, actions + path, n + r))
    if not best[2]:
        return ()
    actions, j, i = best[2]
    out = list(actions)
    while j > 0 and i < end and len(out) < h:
        p = choice[j][i]
        if p >= len(links):
            return ()
        i, r, path = links[p]
        if not path:
            return ()
        out.extend(path)
        j -= r
    return tuple(out[:h])


def eligible(k):
    return (
        not k.feed
        and not k.bridge
        and len(k.pots) == 2
        and len(k.onions) == len(k.plates) == len(k.goals) == 1
        and all(
            len(k.dist[c]) == len(k.moves)
            for c in k.pots + k.onions + k.plates + k.goals + k.counters
        )
    )


def realized(k, z, path, h, opt):
    # Include the ordinary backup after the primary schedule ends.
    ctrl = Controller(opt, True, True, 0)
    n = 0
    for t in range(h):
        a, b = path[t] if t < len(path) else ctrl.pair(decode(k, z, t + 400 - h))
        z, d = step(k, z, a, b)
        n += d
    return n


@lru_cache(256)
def update(k, state, h, opt, path, relay):
    q = proposal(k, state, h, relay)
    if not q:
        return path
    if realized(k, state, q, h, opt) > realized(k, state, path, h, opt):
        return q
    return path


class Team(Standard):
    def pair(self, obs):
        if self.k is None:
            pair = super().pair(obs)
            self.enabled = self.start == 0 and eligible(self.k)
            return pair
        t = obs["step"] - self.start
        if self.enabled and t in (1, 3) and t < len(self.actions):
            z = encode(self.k, obs)
            tail = update(self.k, z, 400 - t, self.option, self.actions[t:], t == 1)
            self.actions = self.actions[:t] + tail
        return super().pair(obs)


def solve(k, z, h, opt):
    path = primary(k, z, h, opt)
    if h != 400 or not eligible(k):
        return path
    for t in range(min(4, len(path))):
        if t >= len(path):
            break
        if t in (1, 3):
            path = path[:t] + update(k, z, h - t, opt, path[t:], t == 1)
        z, _ = step(k, z, *path[t])
    return path
