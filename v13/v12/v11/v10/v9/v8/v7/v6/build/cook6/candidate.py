"""Candidate order-first kitchen scheduling under uncertain supply."""


def set_mode(mode):
    def invoke(actor, z):
        return act(actor, z, mode)

    return invoke


def act(actor, z, mode):
    k, i = actor.k, actor.i
    if not k.bridge or z[i] in k.feed or len(k.bridge) < 4:
        return None
    if "late" in mode:
        if actor.special and actor.generic.error > 0.21:
            actor.cook_ready = True
        if not getattr(actor, "cook_ready", False):
            return None
        timers = z[4]
        mate = z[3 - i]
        hold = z[2 + i]
        avail = mate == 5 or any(h == 5 for c, h in z[5] if z[i] in k.dist[c])
        if max(timers) != 21 or min(timers) > 20 or avail or hold != 3:
            return None
    if not getattr(actor, "cooking", False):
        if not actor.special or actor.generic.error <= 0.21:
            return None
        actor.cooking = True
    actor.special = True
    actor.triggers = getattr(actor, "triggers", 0) + 1
    s, u, v, w = z[i], z[2 + i], z[1 - i], z[3 - i]
    stock = dict(z[5])
    d = k.dist

    def ready(c):
        return s in d[c]

    def nearest(items):
        return min(items, key=lambda c: d[c][s], default=None)

    def step(c):
        return k.first[c][s] if c is not None else 4

    open_pots, cooking = [], []
    timers = dict(zip(k.pots, z[4]))
    for p, t in timers.items():
        if ready(p):
            (open_pots if t > 20 else cooking).append(p)
    if u == 9:
        return step(nearest(c for c in k.goals if ready(c)))
    if u == 5 and cooking:
        pot = min(cooking, key=lambda p: max(d[p][s], timers[p] + 1) + 0.1 * timers[p])
        a = step(pot)
        return 4 if a == 5 and timers[pot] > 0 else a
    plates = [c for c, h in z[5] if h == 5 and ready(c)]
    onions = [c for c, h in z[5] if h == 3 and ready(c)]
    empty = [c for c in k.bridge if c not in stock and ready(c)]
    upcoming = bool(plates) or w == 5 or u == 5
    if u == 3 and open_pots:
        factor = 0 if "near" in mode else 6
        p = min(
            open_pots,
            key=lambda p: d[p][s] + factor * (timers[p] - 21) + 0.45 * k.pot_cost[p],
        )
        if not (
            cooking
            and not upcoming
            and timers[p] == 21
            and ("wait" in mode or "late" in mode)
        ):
            return step(p)
        active = getattr(actor, "stall_clock", 0) + 1
        actor.stall_clock = active
        if "move" in mode and active % 21 >= 15:
            co = nearest(
                c
                for c in k.counters
                if c not in k.bridge and c not in stock and ready(c)
            )
            if co is not None:
                return step(co)
        if "swap" in mode and active % 13 >= 7:
            co = nearest(empty)
            if co is not None:
                return step(co)
        if "free" in mode and active >= 14:
            actor.stall_clock = 0
            return step(p)
        if "walk" in mode:
            a = step(p)
            return 4 if a == 5 else a
        return 4
    if u != 1:
        store = nearest(
            c for c in k.counters if c not in k.bridge and c not in stock and ready(c)
        )
        return step(store if store is not None else nearest(empty))
    if plates and cooking:
        t, p, c = min(
            (max(timers[p] + 1, d[c][s] + k.link[c, p]) + 0.05 * timers[p], p, c)
            for p in cooking
            for c in plates
        )
        if (
            not open_pots
            or not onions
            or timers[p] <= d[c][s] + k.link[c, p] + (-4 if "rush" in mode else 3)
        ):
            return step(c)
    if onions and open_pots:
        return step(
            min(
                onions,
                key=lambda c: d[c][s] + 0.6 * min(k.link[c, p] for p in open_pots),
            )
        )
    if "hold" in mode and onions and not upcoming:
        return step(nearest(onions))
    if empty:
        goal = min(empty, key=lambda c: d[c].get(v, 999) + 0.95 * k.relay[c])
        a = step(goal)
        return a if a != 5 else 4
    return 4
