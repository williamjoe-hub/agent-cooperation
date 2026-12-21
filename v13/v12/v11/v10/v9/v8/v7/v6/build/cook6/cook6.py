"""Coordinate the isolated cook with a hard-to-predict supplier."""


def provision(actor, z):
    """Return an action only on the kitchen side of a long shared counter."""
    k, i = actor.k, actor.i
    s = z[i]
    if len(k.bridge) < 4 or s in k.feed:
        return None
    if actor.special and actor.generic.error > 0.21:
        actor.cook_ready = True
    if not getattr(actor, "cook_ready", False):
        return None
    if not getattr(actor, "cooking", False):
        # Only intervene under imminent starvation.
        if (
            max(z[4]) != 21
            or min(z[4]) > 20
            or z[i + 2] != 3
            or z[3 - i] == 5
            or any(h == 5 for c, h in z[5] if s in k.dist[c])
        ):
            return None
        actor.cooking = True
    actor.special = True

    item, other, mate = z[2 + i], z[1 - i], z[3 - i]
    stock = dict(z[5])
    dist = k.dist

    def go(target):
        return k.first[target][s] if target is not None else 4

    def nearest(sites):
        return min(
            (c for c in sites if s in dist[c]), key=lambda c: dist[c][s], default=None
        )

    timers = dict(zip(k.pots, z[4]))
    filling = [p for p, t in timers.items() if t > 20 and s in dist[p]]
    cooking = [p for p, t in timers.items() if t <= 20 and s in dist[p]]
    if item == 9:
        return go(nearest(k.goals))
    if item == 5 and cooking:
        pot = min(
            cooking, key=lambda p: max(dist[p][s], timers[p] + 1) + 0.1 * timers[p]
        )
        a = go(pot)
        return 4 if a == 5 and timers[pot] > 0 else a

    plates = [c for c, h in z[5] if h == 5 and s in dist[c]]
    onions = [c for c, h in z[5] if h == 3 and s in dist[c]]
    free = [c for c in k.bridge if c not in stock and s in dist[c]]
    if item == 3 and filling:
        pot = min(
            filling,
            key=lambda p: dist[p][s] + 6 * (timers[p] - 21) + 0.45 * k.pot_cost[p],
        )
        # A supplier may keep bringing onions when both pots are busy.
        # Keep one slot free until a plate is actually on its way.
        if cooking and timers[pot] == 21 and not plates and mate != 5:
            return 4
        return go(pot)
    if item != 1:
        # Keep the last handoff lane clear for missing supplies.
        spare = nearest(c for c in k.counters if c not in k.bridge and c not in stock)
        return go(spare if spare is not None else nearest(free))

    if plates and cooking:
        _, pot, plate = min(
            (max(timers[p] + 1, dist[c][s] + k.link[c, p]) + 0.05 * timers[p], p, c)
            for p in cooking
            for c in plates
        )
        if (
            not filling
            or not onions
            or timers[pot] <= dist[plate][s] + k.link[plate, pot] + 3
        ):
            return go(plate)
    if onions and filling:
        return go(
            min(
                onions,
                key=lambda c: dist[c][s] + 0.6 * min(k.link[c, p] for p in filling),
            )
        )
    if free:
        target = min(free, key=lambda c: dist[c].get(other, 999) + 0.95 * k.relay[c])
        a = go(target)
        return 4 if a == 5 else a
    return 4
