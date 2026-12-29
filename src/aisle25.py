"""Commit to a route around a stalled ring or make room in a narrow terminal aisle."""

from functools import lru_cache

from dynamics import encode
from robust import journeys
from work13 import area, enact
import express25
import united24


def jobs(k, h, v, timers, items, held):
    """List currently useful stations, downstream costs and readiness times."""
    loads = tuple(p for p, t in zip(k.pots, timers) if t > 20)
    food = tuple((p, t) for p, t in zip(k.pots, timers) if t <= 20)
    if h == 9:
        return tuple((c, 0, 0) for c in k.goals)
    if h == 3 and loads:
        return tuple((c, 2 * (timers[k.pots.index(c)] - 21), 0) for c in loads)
    if h == 5 and food:
        return tuple((c, 0.45 * min(k.link[c, g] for g in k.goals), t) for c, t in food)
    if h != 1:
        occupied = dict(items)
        return tuple((c, 0, 0) for c in k.counters if c not in occupied)
    options = [(c, -40, 0) for c, w in items if w == 9]
    if food:
        overlap = 9 if v == 5 and len(food) == 1 and held < 25 else -5
        for c in k.plates + tuple(c for c, w in items if w == 5):
            options.append((c, overlap + 0.5 * min(k.link[c, p] for p, t in food), 0))
    if loads:
        for c in k.onions + tuple(c for c, w in items if w == 3):
            options.append((c, 0.5 * min(k.link[c, p] for p in loads), 0))
    return options


def detour(k, s, h, v, timers, items, blocked, held):
    # No passing is possible. On a loop the rest of the floor is still connected.
    paths = journeys(k, s, blocked)
    choices = []
    for c, cost, ready in jobs(k, h, v, timers, items, held):
        for _, path in paths.get(c, ()):
            if ready >= len(path):
                path = path[:-1] + (4,) * (ready + 1 - len(path)) + (5,)
            choices.append((len(path) + cost, len(path), c, path))
    if choices:
        return min(choices)[-1]
    # The occupied tile itself is the only access to the target. Approach the
    # other side to let the partner leave before asking for the same tile again.
    out = []
    for _ in range(len(k.floor) - 2):
        choices = [
            (u, a)
            for a, u in enumerate(k.moves[s][:4])
            if u // 4 not in (s // 4, blocked)
        ]
        if not choices:
            break
        blocked = s // 4
        s, a = min(choices)
        out.append(a)
    return tuple(out)


@lru_cache(64)
def lanes(k):
    """Chains from a dead end to their first junction, in increasing exit order."""
    steps = (-k.w, k.w, 1, -1)
    neighbors = {x: tuple(x + d for d in steps if x + d in k.floor) for x in k.floor}
    out = []
    for x, exits in neighbors.items():
        if len(exits) != 1:
            continue
        chain = [x, exits[0]]
        while len(neighbors[chain[-1]]) == 2:
            p, q = neighbors[chain[-1]]
            chain.append(p if chain[-2] == q else q)
        gate = chain[-1]
        if len(neighbors[gate]) < 3:
            continue
        depth = {c: d for d, c in enumerate(reversed(chain))}
        dist = {gate: 0}
        bfs = [gate]
        for u in bfs:
            for c in neighbors[u]:
                if c not in dist:
                    dist[c] = dist[u] + 1
                    bfs.append(c)
        onion = any(k.onions[0] + d in depth and k.onions[0] + d != gate for d in steps)
        out.append((chain, depth, dist, onion))
    return neighbors, steps, out


def clear_lane(k, z, i, old, r):
    neighbors, steps, all_lanes = lanes(k)
    x, y, h, v, timers = z[i] // 4, z[1 - i] // 4, z[2 + i], z[3 - i], z[4]
    for chain, depth, dist, onion in all_lanes:
        if x not in depth:
            continue
        gate = chain[-1]
        inner = chain[-2]
        if y in depth and depth[y] > depth[x]:
            if r.dry < 4 or r.errors < 2:
                continue
            # Retreat past the junction. Leave the likely next job accessible.
            route = chain[chain.index(x) + 1 :]
            spare = [c for c in neighbors[gate] if c != inner]
            if v == 9:
                want = k.goals
            elif v == 3:
                want = tuple(p for p, t in zip(k.pots, timers) if t > 20)
            elif v == 5:
                want = tuple(p for p, t in zip(k.pots, timers) if t <= 20)
            else:
                want = k.plates if min(timers) < 10 else k.onions
            if not want:
                want = k.onions
            route.append(
                max(
                    spare,
                    key=lambda c: (
                        min(k.dist[p][4 * c] for p in want),
                        len(neighbors[c]),
                    ),
                )
            )
            moves = tuple(steps.index(b - a) for a, b in zip([x] + route, route))
            return moves + (4,) * (min(5, depth[y]) + 1)
        # Two empty cooks heading for a single-file onion dispenser. Let the
        # approaching cook through instead of forcing a reversal at the end.
        if x != gate or y in depth or not onion:
            continue
        if h != 1 or v != 1 or min(timers) <= 12:
            continue
        if dist[y] > min(5, len(chain) + 1):
            continue
        if old is not None and dist[old[1 - i] // 4] < dist[y]:
            continue
        side = [c for c in neighbors[x] if c != inner and c != y]
        if not side:
            continue
        peer = min(side, key=lambda c: k.dist[k.onions[0]][4 * c]) if dist[y] > 1 else y
        best = max(
            side,
            key=lambda c: (
                abs(c % k.w - y % k.w) + abs(c // k.w - y // k.w),
                len(neighbors[c]),
                c != peer,
            ),
        )
        return (steps.index(best - x),) + (4,) * max(2, dist[y] + 1)


class History:
    def __init__(self):
        self.z = None
        self.a = 4
        self.ours = self.theirs = self.dry = self.errors = self.cooldown = 0
        self.visits = {}
        self.path = []

    def observe(self, k, z, i):
        old = self.z
        self.z = z
        if old is None:
            return
        self.cooldown = max(0, self.cooldown - 1)
        if k.ring:
            self.ours = self.ours + 1 if z[i + 2] == old[i + 2] else 0
            self.theirs = self.theirs + 1 if z[3 - i] == old[3 - i] else 0
            progress = any(
                t > 20 and u < t or u > 20 and t <= 20 for t, u in zip(old[4], z[4])
            )
            progress |= (
                9 in old[2:4] and 1 in z[2:4] and old[5] == z[5] and 9 not in z[2:4]
            )
            self.dry = 0 if progress else self.dry + 1
            if progress or not self.ours:
                self.errors = 0
                self.visits.clear()
            if not self.ours or not self.theirs:
                self.path.clear()
            x = z[i] // 4
            self.visits[x] = self.visits.get(x, 0) + 1
        elif old[2:] != z[2:]:
            self.errors = self.dry = 0
        else:
            self.dry += 1
        self.errors += int(k.moves[old[i]][self.a] // 4 != z[i] // 4)
        return old

    def next(self, k, x, y):
        if self.path:
            cell, a = self.path.pop()
            if cell == x and k.moves[x * 4][a] // 4 != y:
                return a
            self.path.clear()

    def commit(self, k, s, path):
        for a in path:
            self.path.append((s // 4, a))
            s = k.moves[s][a]
        self.path.reverse()
        self.cooldown = 4 + len(path) // 2 if k.ring else len(path) + 2


def attempt(k, z, i, r, left):
    family = area(k)
    if family not in (1, 3) or len(k.onions) != 1 or not k.plates or not k.goals:
        return
    if family == 3 and (left < 3 or not lanes(k)[2]):
        return
    old = r.observe(k, z, i)
    x, y = z[i] // 4, z[1 - i] // 4
    a = r.next(k, x, y)
    if a is not None:
        return a
    if r.cooldown:
        return
    if k.ring:
        if left < 5 or r.dry < 27 or r.ours < 17 or r.theirs < 19 or r.errors < 3:
            return
        if max(r.visits.values(), default=0) < 5:
            return
        path = detour(k, z[i], z[2 + i], z[3 - i], z[4], z[5], y, r.theirs)
        if path:
            r.errors = 0
    else:
        path = clear_lane(k, z, i, old, r)
    if path:
        r.commit(k, z[i], path)
        return r.next(k, x, y)


def choose(e, obs, old):
    express25.enable(e)
    if area(e.k) not in (1, 3):
        return united24.choose(e, obs, old)
    if not hasattr(e, "aisle25"):
        e.aisle25 = History()
    r = e.aisle25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = united24.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
