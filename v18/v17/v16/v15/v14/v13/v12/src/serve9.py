"""Short, cancellable serving assignments for unfamiliar connected kitchens."""
from functools import lru_cache

from robust import journeys


@lru_cache(256)
def connected(k):
    sites = k.pots + k.plates + k.onions + k.goals + k.counters
    return not (k.bridge or k.feed) and all(len(k.dist[c]) == len(k.moves) for c in sites)


def next_stop(k, s, hand, timers, loose):
    """Compare complete trips, including the serving side chosen at a pot."""
    pots = [(p, t) for p, t in zip(k.pots, timers) if t <= 20]
    plates = k.plates + tuple(c for c, v in loose if v == 5)
    items = dict(loose)
    if not pots:
        return None
    if hand == 5:
        targets = pots
    elif hand == 3:
        targets = [(p, 0) for p, t in zip(k.pots, timers) if t > 20]
        if min((k.dist[p][s] for p, t in targets), default=99) > 2:
            targets += [(c, 0) for c in k.counters if c not in items]
    else:
        targets = [(c, 0) for c in plates]
        targets.extend((c, 0) for c, v in loose if v == 9)

    def cost(face, c, timer, duration):
        if hand == 5:
            return max(timer + 1, duration) + min(k.dist[g][face] for g in k.goals)
        if hand == 3:
            return duration + min(k.dist[b][face] for b in plates) + (0 if c in k.pots else 1.5)
        if items.get(c) == 9:
            return duration - 30
        return min(
            max(t + 1, duration + k.dist[p][face])
            + 0.15 * min(k.link[p, g] for g in k.goals)
            for p, t in pots
        ) + duration * 0.05

    routes = journeys(k, s, -1)
    return min(
        (
            (cost(face, c, timer, len(path)), len(path), path, c)
            for c, timer in targets
            for face, path in routes.get(c, ())
        ),
        default=None,
    )


def propose(actor, z, remaining, default, threshold=0.05, error=0.27):
    """Override at most six turns, then allow ten turns for normal cooperation."""
    k, i = actor.k, actor.i
    if not actor.unseen or not connected(k):
        return default
    alt = actor.generic
    j = 1 - i
    s, q, hand, mate, timers, loose = z[i], z[j], z[2+i], z[2+j], z[4], z[5]
    t = 400 - remaining
    if not hasattr(actor, "rescue9"):
        actor.rescue9 = None
        actor.until9 = -19
        actor.active9 = False
        actor.work9 = 0
        actor.wait9 = actor.ready9 = actor.idle9 = actor.blocked9 = actor.missing9 = 0
    last = actor.rescue9
    actor.rescue9 = z
    if last:
        if mate == 1:
            actor.work9 += {3: 1, 9: 2}.get(last[2+j], 0)
        if any(last[m] == 9 and z[m] == 1 for m in (2, 3)):
            actor.active9 = False
    actor.wait9 = actor.wait9 + 1 if last and last[2+j] == mate else 0
    actor.idle9 = actor.idle9 + 1 if last and last[2:] == z[2:] else 0
    actor.blocked9 = actor.blocked9 + 1 if last and last[i] // 4 == s // 4 else 0
    actor.ready9 = actor.ready9 + 1 if min(timers) == 0 else 0
    actor.missing9 = actor.missing9 + 1 if min(timers) <= 20 and mate not in (5, 9) else 0
    if hand == 9:
        return default
    if min(timers) > 20:
        actor.active9 = False
        return default
    if actor.acc < 10 or min(actor.scores) < 0.15 * actor.acc:
        return default
    if t >= actor.until9:
        actor.active9 = False
    if not actor.active9:
        limited = (
            alt.n >= 25 and min(actor.scores) >= 0.31 * actor.acc
            and alt.error > error and actor.work9 < threshold * alt.n
        )
        stalled = (
            (actor.idle9 >= 8 and actor.ready9 >= 6)
            or (actor.wait9 >= 25 and actor.missing9 >= 8)
        )
        if not (limited and stalled and t >= actor.until9 + 10):
            return default
        actor.until9 = t + 6
        actor.active9 = True
    if hand != 5 and mate in (5, 9) and max(timers) > 20:
        actor.active9 = False
        return default
    chosen = next_stop(k, s, hand, timers, loose)
    if chosen is None:
        return default
    _, _, path, site = chosen
    a = path[0]
    if a == 5 and hand == 5 and timers[k.pots.index(site)]:
        return 4
    if a < 4 and k.moves[s][a] // 4 == q // 4:
        detour = k.detour(s, q // 4, site)
        if detour >= 0:
            return detour
        if actor.blocked9 >= 2:
            return default
    return a


def limited(actor, z, remaining, default):
    from passage8 import difficult
    if not actor.unseen or actor.k.ring or not difficult(actor.k):
        return default
    return propose(actor, z, remaining, default)

