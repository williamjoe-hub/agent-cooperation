"""Replenishment under uncertain cooperation across a separating counter."""


def provision(actor, z):
    """Call after the style update; return None to let the old planner act."""
    k, i = actor.k, actor.i
    if len(k.bridge) < 4 or z[i] not in k.feed:
        return None
    if not getattr(actor, "replenishing", False):
        if not actor.special or actor.generic.error <= 0.21:
            return None
        # A partial supply run loses much of its value if interrupted.
        actor.replenishing = True
    actor.special = True
    # On a long handoff line the partner may oscillate between two
    # targets. When their hands and all timers stay unchanged, move
    # the urgent resource to a counter closer to them.
    before = getattr(actor, "hatch_prev", None)
    actor.hatch_prev = z
    if before and z[3 - i] == before[3 - i] and z[4] == before[4]:
        actor.hatch_delay += 1
    else:
        actor.hatch_delay = 0
    if actor.hatch_delay >= 23:
        s = z[i]
        stock = dict(z[5])
        occupied = [b for b in k.bridge if b in stock]
        free = [
            b
            for b in k.bridge
            if b not in stock and b != getattr(actor, "hatch_source", None)
        ]
        if z[2 + i] == 1 and occupied:
            want = 5 if min(z[4]) == 0 else 3
            goal = min(occupied, key=lambda b: (stock[b] != want, k.dist[b][s]))
            actor.hatch_source = goal
            return k.first[goal][s]
        if z[2 + i] != 1 and free:
            goal = min(free, key=lambda b: k.dist[b].get(z[1 - i], 0))
            a = k.first[goal][s]
            if a == 5:
                actor.hatch_delay = 0
            return a
    return supply(k, z, i)


def supply(k, z, i):
    s, h, mate = z[i], z[2 + i], z[3 - i]
    d, stock = k.dist, dict(z[5])
    need = sum(max(t - 20, 0) for t in z[4])
    free = [b for b in k.bridge if b not in stock]
    plates = mate == 5 or any(stock.get(b) == 5 for b in k.bridge)
    onions = sum(stock.get(b) == 3 for b in k.bridge) + (mate == 3)
    if h == 1:
        plate_due = min(z[4]) <= 20 and not plates
        sources = k.plates if plate_due else k.onions
        goal = min(
            (c for c in sources if s in d[c]), key=lambda c: d[c][s], default=None
        )
        if goal is None:
            return 4
        a = k.first[goal][s]
        if a == 5 and (not free or (not plate_due and onions >= min(2, need))):
            return 4
        return a
    if h == 3 and onions >= need:
        # Store surplus on the supply side. Otherwise the cook could
        # grab an onion while both pots are busy and lose the ability to plate.
        staging = [
            c for c in k.counters if c not in k.bridge and c not in stock and s in d[c]
        ]
        if not staging:
            return 4
        target = min(staging, key=lambda c: d[c][s])
    elif free:
        target = min(free, key=lambda b: d[b][s] + 1.1 * k.relay[b])
    else:
        return 4
    return k.first[target][s]
