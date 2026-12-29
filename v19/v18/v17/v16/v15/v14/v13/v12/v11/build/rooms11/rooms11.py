"""Break prolonged stalls in connected kitchens divided by several walls.

The job queue and history live on the episode's Responder. Only static
geometry and deterministic shortest paths are cached.
"""
from functools import lru_cache

from cross import predict
from dynamics import step
from robust import journeys


@lru_cache(128)
def divided(k):
    if k.bridge or k.feed or k.ring or len(k.pots) != 2:
        return False
    if any(len(dist) != len(k.moves) for dist in k.dist.values()):
        return False
    for axis in (0, 1):
        levels = {}
        for cell in k.floor:
            pos = divmod(cell, k.w)[axis]
            levels[pos] = levels.get(pos, 0) + 1
        if sum(n == 1 for t, n in levels.items()
               if min(levels) < t < max(levels)) >= 2:
            return True
    return False


def _escape(a, z, remaining):
    k, i = a.k, a.i
    j = 1 - i
    s, q, held, other, timers, items = z[i], z[j], z[i+2], z[j+2], z[4], z[5]
    if not hasattr(a, "room_previous"):
        a.room_previous = None
        a.room_wait = a.room_occupied = 0
        a.room_path = []
    old = a.room_previous
    a.room_previous = z
    if old is not None:
        a.room_wait = a.room_wait + 1 if old[2:] == z[2:] else 0
        a.room_occupied = a.room_occupied + 1 if old[j] // 4 == q // 4 else 0
        if old[i+2] != held or old[4:] != z[4:]:
            a.room_path.clear()
    path = a.room_path
    if path:
        pose, action = path[-1]
        if s == pose and k.moves[s][action] // 4 != q // 4:
            return path.pop()[1]
        path.clear()
    if a.generic.n < 12 or remaining <= 25:
        return None
    if a.room_wait < 15 and (a.room_wait < 8 or a.room_occupied < 3):
        return None

    # A pot can have several serving faces in different rooms. Optimize
    # over the faces that are reachable without crossing the occupied cell.
    available = journeys(k, s, q // 4)
    need = [p for p, t in zip(k.pots, timers) if t > 20]
    active = [p for p, t in zip(k.pots, timers) if t <= 20]
    if held == 3:
        targets = need
    elif held == 5:
        targets = active
    elif held == 9:
        targets = k.goals
    elif active and other != 5:
        targets = k.plates
    else:
        targets = k.onions + tuple(c for c, h in items if h == 3)
    candidates = []
    for c in targets:
        extra = 2 * (timers[k.pots.index(c)] - 21) if held == 3 else 0
        for _, moves in available.get(c, ()):
            candidates.append((len(moves) + extra, moves, c))
    if not candidates:
        return None
    _, moves, target = min(candidates)
    if held == 5 and timers[k.pots.index(target)] > 0 and moves[0] == 5:
        return None
    for m in moves[:6]:
        path.append((s, m))
        s = k.moves[s][m]
    path.reverse()
    return path.pop()[1]


def propose(a, z, remaining):
    """Call before Responder.policy observes this turn. None retains V10."""
    if not divided(a.k):
        return None
    action = _escape(a, z, remaining)
    if action is None:
        return None
    g, i, j = a.generic, a.i, 1 - a.i
    g.observe(z)
    if a.prev is not None:
        a.acc = 0.992 * a.acc + 1
        for m in range(3):
            b = predict(a.k, a.prev, j, m)
            pair = (b, a.last) if i else (a.last, b)
            u, _ = step(a.k, a.prev, *pair)
            miss = int(z[j] != u[j] or z[j+2] != u[j+2])
            a.scores[m] = 0.992 * a.scores[m] + miss
    a.prev = z
    a.last = g.last = action
    g.plan.clear()
    g.solo.clear()
    a.reference.prev = None
    a.reference.plan.clear()
    a.bridge.clear()
    return action
