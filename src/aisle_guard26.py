"""Recovery for blocked stations and single-file terminal aisles."""

from functools import lru_cache
from heapq import heappop, heappush
from dynamics import step
from robust import journeys
from aisle25 import lanes
from work13 import area
from spring25 import eligible


@lru_cache(48)
def pockets(k):
    """Chains with a single entrance and a usable station along their walls."""
    if k.ring:
        return ()
    neighbors, moves, aisles = lanes(k)
    out = []
    for chain, depth, dist, onion in aisles:
        gate = chain[-1]
        edges = {x: moves.index(y - x) for x, y in zip(chain, chain[1:])}
        faces = {
            c: min(depth[x] for x in chain[:-1] if c - x in moves)
            for c in k.pots + k.plates + k.onions + k.goals
            if any(c - x in moves for x in chain[:-1])
        }
        if not faces:
            continue
        out.append((gate, chain[-2], depth, dist, edges, faces))
    return tuple(out)


def want(k, h, v, ts):
    if h == 9:
        return k.goals
    if h == 3:
        return tuple(p for p, t in zip(k.pots, ts) if t > 20)
    if h == 5:
        return tuple(p for p, t in zip(k.pots, ts) if t <= 20)
    return (k.onions if max(ts) > 20 else ()) + (
        k.plates if min(ts) <= 20 and (max(ts) <= 20 or v != 5) else ()
    )


def clear(k, s, y, inside, h, v, ts):
    x = s // 4
    goal = want(k, v, h, ts)
    options = []
    neighbors, moves, _ = lanes(k)
    for c in neighbors[x]:
        if c in (inside, y):
            continue
        spare = min((k.dist[p][4 * c] for p in goal), default=0)
        options.append((spare + 0.8 * len(neighbors[c]), c))
    if options:
        return moves.index(max(options)[1] - x)


def pressure(k, z, i, r):
    s, q, h, v, ts, it = z[i], z[1 - i], z[i + 2], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    for gate, inside, depth, dist, edges, faces in pockets(k):
        if x not in depth:
            continue
        dx = depth[x]
        dy = depth.get(y, -dist[y])
        if dy < 0:
            continue
        if dx > dy:
            # The inner cook cannot pass the outer one. Take only jobs that
            # remain reachable on this side and otherwise keep moving out.
            need = want(k, h, v, ts)
            remain = [c for c in need if c in faces and faces[c] > dy]
            if remain:
                feasible = journeys(k, s, y)
                if any(c in feasible for c in remain):
                    continue
            if h == 1 and any(c in journeys(k, s, y) and w == 9 for c, w in it):
                continue
            return edges[x]
        if dy > dx:
            if r.dry < 3 and not r.clash:
                continue
            need = want(k, h, v, ts)
            if any(c in faces and faces[c] == dx and k.dist[c][s] <= 2 for c in need):
                continue
            if dx:
                return edges[x]
            return clear(k, s, y, inside, h, v, ts)


def inner(k, z, i, r):
    """Do an interior job or keep moving toward the only exit."""
    s, q, h, _v, ts, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    for gate, inside, depth, dist, edges, faces in pockets(k):
        if x not in depth or y not in depth:
            continue
        dx, dy = depth[x], depth[y]
        if dx <= dy:
            continue
        if r.last_hand < 4 and not r.clash and r.dry < 5:
            continue
        routes = journeys(k, s, y)
        free = [p for p, t in zip(k.pots, ts) if t > 20 and p in routes]
        hot = [(p, t) for p, t in zip(k.pots, ts) if t <= 20 and p in routes]
        choices = []
        if h == 9:
            choices.extend(
                (len(routes[c][0][1]), routes[c][0][1][0]) for c in k.goals if c in routes
            )
        elif h == 5:
            for c, t in hot:
                path = routes[c][0][1]
                choices.append((max(len(path), t + 1), 4 if len(path) == 1 and t else path[0]))
        elif h == 3:
            choices.extend((len(routes[c][0][1]), routes[c][0][1][0]) for c in free)
        elif h == 1:
            for c, w in it:
                if c in routes and (w == 9 or w == 3 and free or w == 5 and hot):
                    choices.append((len(routes[c][0][1]), routes[c][0][1][0]))
            if free:
                choices.extend(
                    (len(routes[c][0][1]), routes[c][0][1][0]) for c in k.onions if c in routes
                )
            if hot:
                choices.extend(
                    (len(routes[c][0][1]), routes[c][0][1][0]) for c in k.plates if c in routes
                )
        if not choices:
            return edges[x]
        if r.dry >= 13:
            return min(choices)[1]


@lru_cache(32)
def critical(k):
    if area(k) != 3:
        return False
    for gate, inside, depth, dist, edges, faces in pockets(k):
        if max(faces.values(), default=0) < 2:
            continue
        if any(c in k.pots for c in faces) and len(faces) >= 2:
            return True
        for c in faces:
            if all(s // 4 in depth for s, d in k.dist[c].items() if d == 1):
                return True
    return False


def opening(k, z, i, r, h, solver):
    """Reserve the near side of a narrow passage before the first deadlock."""
    ready = eligible(r, 4)
    if r.t < 9 and min(r.fail) <= 1 and r.short < 1.55:
        r.active = ready = True
    if not ready or r.count >= 3:
        if r.t < 14 or min(r.fail) <= 0.10 * r.t:
            return pressure(k, z, i, r)
        return
    if not r.route:
        seq = solver(k, z, i, r.style, min(h, 155), 0)
        if not seq:
            r.cool = 4
            r.active = False
            return pressure(k, z, i, r)
        r.commit(k, z, i, seq, 44)
    return r.route.pop()[1]


@lru_cache(2048)
def detour(k, s, h, ts, it, y, extended):
    """Bounded event search for a delivery while avoiding the occupied cell.

    Exclude inaccessible burners before choosing the next inventory. A plate
    for an unreachable ready soup may have to be left on a counter so that
    the second burner can be used.
    """
    reach = journeys(k, s, y)
    goal = k.goals[0]
    if goal not in reach:
        return ()
    pots = tuple((p, j) for j, p in enumerate(k.pots) if p in reach)
    if not pots and h != 9 and not any(v == 9 and c in reach for c, v in it):
        return ()
    costs = {}
    todo = [(0, (s, h, ts, it), ())]
    best = ()
    budget = 225 if extended else 160
    while todo and budget:
        d, node, seq = heappop(todo)
        if best and d >= len(best):
            break
        if d > costs.get(node, 999):
            continue
        budget -= 1
        s, h, ts, it = node
        routes = journeys(k, s, y)
        if h == 9:
            candidate = seq + routes[goal][0][1]
            if not extended:
                return candidate
            if not best or len(candidate) < len(best):
                best = candidate
            continue
        load = any(ts[j] > 20 for p, j in pots)
        cook = any(ts[j] <= 20 for p, j in pots)
        if h == 1:
            options = []
            if load:
                options.extend(k.onions)
            if cook:
                options.extend(k.plates)
            options.extend(c for c, v in it if v == 9 or v == 3 and load or v == 5 and cook)
        else:
            options = [p for p, j in pots if (h == 3) == (ts[j] > 20)]
            if not options or (h == 3 and cook and not seq):
                stock = dict(it)
                free = [c for c in k.counters if c in routes and c not in stock]
                options.extend(sorted(free, key=lambda c: len(routes[c][0][1]))[:2])
        for c in options:
            p = k.pots.index(c) if c in k.pots else -1
            if p >= 0:
                hv = 1 if h == 3 else 9
                inv = it
            elif c in k.counters:
                items = dict(it)
                if h == 1:
                    hv = items.pop(c)
                else:
                    items[c] = h
                    hv = 1
                inv = tuple(sorted(items.items()))
            else:
                hv = 3 if c in k.onions else 5
                inv = it
            for f, path in routes.get(c, ()):
                dt = max(len(path), ts[p] + 1 if h == 5 and p >= 0 else 0)
                if d + dt > 108:
                    continue
                new_ts = tuple(
                    (23 if h == 5 else 19 if t == 21 else t - 1)
                    if j == p
                    else max(0, t - dt)
                    if t <= 20
                    else t
                    for j, t in enumerate(ts)
                )
                end = f, hv, new_ts, inv
                if d + dt >= costs.get(end, 999):
                    continue
                costs[end] = d + dt
                route = seq + path[:-1] + (4,) * (dt - len(path)) + (5,)
                heappush(todo, (d + dt, end, route))
    return best


def provoke(k, s, h, v, ts, it, y, r):
    # A stationary cook can cover the sole access tile of a station. A useful
    # inventory change can open a different route for that cook.
    routes = journeys(k, s, y)
    shelf = dict(it)
    if h == 1:
        places = [c for c, w in it if c in routes]
        places.extend(c for c in k.onions + k.plates if c in routes)
    elif h in (3, 5):
        places = [c for c in k.counters if c in routes and c not in shelf]
        valid = [
            p
            for p, t in zip(k.pots, ts)
            if p in routes and (h == 3 and t > 20 or h == 5 and t == 0)
        ]
        if valid:
            return min((routes[c][0][1] for c in valid), key=len)
    else:
        places = []
    if not hasattr(r, "probed"):
        r.probed = {}
    if places:
        c = min(places, key=lambda c: len(routes[c][0][1]) + 5 * r.probed.get(c, 0))
        r.probed[c] = r.probed.get(c, 0) + 1
        return routes[c][0][1]
    places = [c for c in routes if len(routes[c][0][1]) >= 4]
    if places:
        c = min(places, key=lambda c: 2 * abs(len(routes[c][0][1]) - 6) + 6 * r.probed.get(c, 0))
        r.probed[c] = r.probed.get(c, 0) + 1
        return routes[c][0][1][:-1]
    return ()


def escape(k, z, i, r, horizon, extended=True):
    """Switch to the reachable work area when the partner remains stuck."""
    s, q, h, v, ts, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    if not hasattr(r, "backup"):
        r.backup = []
        r.waiting = 0
        r.solo_plans = 0
    if r.backup:
        p, w, a = r.backup[-1]
        if p == (s, h, ts, it) and w == (q // 4, v):
            r.backup.pop()
            return a
        r.backup.clear()
    if r.waiting:
        r.waiting -= 1
        return
    if horizon < 4 or r.solo_plans >= 45:
        return
    if extended:
        if not (
            r.still >= 16
            and r.peer_hand >= 18
            or r.still >= 8
            and r.dry >= 19
            or r.peer_hand >= 34
            and r.dry >= 19
            and r.last_hand >= 16
            or r.dry >= 30
            and r.last_hand >= 15
            and r.peer_hand >= 19
            or r.dry >= 21
            and r.count >= 5
        ):
            return
    else:
        if not (
            r.still >= 12
            and r.peer_hand >= 14
            or r.still >= 7
            and r.dry >= 17
            or r.peer_hand >= 29
            and r.dry >= 11
            and r.last_hand >= 12
            or r.dry >= 24
            and r.last_hand >= 13
            and r.peer_hand >= 16
            or r.dry >= 13
            and r.count >= 5
        ):
            return
    r.solo_plans += 1
    seq = detour(k, s, h, ts, it, q // 4, extended)
    if not seq and extended and r.dry >= 27 and r.still >= 9 and r.peer_hand >= 25:
        seq = provoke(k, s, h, v, ts, it, q // 4, r)
    if not seq:
        r.waiting = 5
        return
    before = (s, q, h, v, ts, it)
    for t, a in enumerate(seq[: min(horizon, 34)]):
        p = before
        r.backup.append(((p[0], p[2], p[4], p[5]), (p[1] // 4, p[3]), a))
        before, _ = step(k, p, a, 4)
    r.backup.reverse()
    return r.backup.pop()[2]
