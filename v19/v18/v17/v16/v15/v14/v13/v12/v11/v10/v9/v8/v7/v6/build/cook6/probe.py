"""Intervene only after both pots remain ready without plates."""


def pick(actor, z, mode):
    k, i = actor.k, actor.i
    s = z[i]
    if len(k.bridge) < 4 or s in k.feed:
        return None
    if actor.special and actor.generic.error > 0.21:
        actor.detected = True
    if not getattr(actor, "detected", False):
        return None
    if max(z[4]) or z[3 - i] == 5 or any(h == 5 for _, h in z[5]):
        actor.ready_wait = 0
        return None
    actor.ready_wait = getattr(actor, "ready_wait", 0) + 1
    if actor.ready_wait < (55 if mode == "late55" else 12):
        return None
    stock = dict(z[5])
    d = k.dist
    hold = z[i + 2]
    free = [c for c in k.bridge if c not in stock and s in d[c]]
    if hold == 1:
        goals = [c for c in k.bridge if stock.get(c) == 3 and s in d[c]]
        if not goals and mode != "clear":
            goals = [c for c, h in z[5] if h == 3 and s in d[c]]
    elif hold == 3:
        goals = [
            c for c in k.counters if c not in stock and c not in k.bridge and s in d[c]
        ]
        if mode in ("juggle", "late55"):
            goals = free or goals
        if mode == "keep" and actor.ready_wait % 16 < 10:
            return 4 if actor.special else None
    else:
        return None
    if not goals:
        return None
    actor.special = True
    actor.triggers = getattr(actor, "triggers", 0) + 1
    return k.first[min(goals, key=lambda c: d[c][s])][s]
