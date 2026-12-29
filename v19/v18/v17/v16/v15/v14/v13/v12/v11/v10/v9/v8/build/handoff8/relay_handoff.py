"""Supply pacing from observed cook performance on two separated kitchens."""
from functools import lru_cache


@lru_cache(128)
def layout(k):
    if len(k.pots) != 2 or len(k.plates) != 1 or len(k.goals) != 1:
        return None
    if len(k.bridge) == 3 and len(k.onions) == 2 and len(k.floor) == 6:
        return 'short'
    # The calibrated long pass has pots on opposite ends. Plates and
    # deliveries are both close to the upper pot, onions far from them.
    if len(k.bridge) == 7 and len(k.onions) == 1 and k.w == 9:
        p, q = k.pots
        if (k.link[p, q] >= 7 and k.link[p, k.goals[0]] <= 3
                and k.link[q, k.goals[0]] >= 8
                and k.link[k.plates[0], k.bridge[0]] <= 4
                and k.link[k.onions[0], k.bridge[0]] >= 7):
            return 'long'
    return None


@lru_cache(128)
def cost(k):
    L = k.link

    def relay(source, p):
        return min(max(L[b, p], L[source, b]) + .25 * (L[b, p] + L[source, b])
                   for b in k.bridge)

    return {p: 3 * relay(k.onions[0], p) + relay(k.plates[0], p)
            + L[p, k.goals[0]] for p in k.pots}


def response(ep, z, remaining):
    k, i = ep.k, ep.role
    if z[i] not in k.feed:
        return None
    lane = layout(k)
    if lane is None:
        return None
    a = ep.response
    if not getattr(a, 'pacing', False):
        if lane == 'short':
            if a.acc < 14 or min(a.scores) <= .12 * a.acc:
                return None
        else:
            a.uncertain_steps = getattr(a, 'uncertain_steps', 0) + int(a.special)
            if a.uncertain_steps < 50:
                return None
        a.pacing = True

    s, h, v, ts, items = z[i], z[2 + i], z[3 - i], z[4], z[5]
    occupied = dict(items)
    short = lane == 'short'
    free = [b for b in k.bridge if b not in occupied]
    if not short and not free:
        return 4
    stock = items if not short else [(b, a) for b, a in items if b in k.bridge]
    plates = (v == 5) + sum(a == 5 for _, a in stock)
    onions = (v == 3) + sum(a == 3 for _, a in stock)
    vacant = sum(max(t - 20, 0) for t in ts)
    left = vacant - onions
    # Three accounted-for onions per dish. A plate or onion in the
    # receiving cook's hand still belongs to the current batch.
    extra = 6 - left - 3 * plates
    if short:
        middle = s // 4 >= k.onions[1] and extra < 4
        if h == 1:
            due = extra >= 6 or (remaining < 24 and min(ts) <= 20 and not plates)
            return k.first[k.plates[0] if due else k.onions[int(middle)]][s]
        if h == 5:
            return k.first[k.bridge[1]][s] if free else 4
        if left <= 0 and v not in (5, 9):
            return 4
        return k.first[k.bridge[int(middle)]][s]

    active = min(ts) <= 20
    if h == 1:
        due = extra >= 5 or (active and not plates and (min(ts) == 0 or remaining < 33))
        action = k.first[k.plates[0] if due else k.onions[0]][s]
        if action == 5 and not due and (onions >= 3 or left <= 0):
            return 4
        return action
    if h == 3 and (onions >= 3 or (left <= 0 and v != 9)):
        return 4
    if h == 5 and not active and remaining >= 28:
        return 4
    choices = [(p, t) for p, t in zip(k.pots, ts) if (h == 3) == (t > 20)]
    budget = cost(k)

    def value(b):
        rank = min((k.link[b, p] + .25 * budget[p]
                    + (3 * (t - 21) if h == 3 else .4 * t)
                    for p, t in choices), default=k.relay[b])
        return k.dist[b][s] + rank

    return k.first[min(free, key=value)][s]


