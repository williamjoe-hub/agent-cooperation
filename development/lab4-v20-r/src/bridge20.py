"""Role selection at two stoves with a long onion run on one side."""

from decision10 import kind
from dynamics import encode
from switch14 import Match


def _stations(k, s):
    # Both cooks reach the two stoves. Only one cook has a short supply
    # circuit. Its partner can take responsibility for serving.
    sites = []
    for cells in (k.onions, k.plates, k.goals):
        reachable = [c for c in cells if s in k.dist[c]]
        if len(reachable) != 1:
            return None
        sites.append(reachable[0])
    if min(k.link[sites[0], p] for p in k.pots) <= 3:
        return None
    if min(k.link[c, p] for c in k.onions for p in k.pots) > 3:
        return None
    return tuple(sites)


def _serve(r, k, z, i, remaining):
    s, q, held, partner = z[i], z[1 - i], z[i + 2], z[3 - i]
    timers, stock = z[4], dict(z[5])
    onion, plate, goal = r.stations
    d = k.dist

    def go(c, wait=False):
        action = k.first[c][s]
        return 4 if wait and action == 5 else action

    def park():
        slots = [c for c in k.counters if c not in stock and s in d[c]]
        if slots:
            return go(min(slots, key=lambda c: d[c][s]))

    def take(item, dispenser):
        choices = [dispenser] + [c for c, h in stock.items() if h == item and s in d[c]]
        return go(min(choices, key=lambda c: d[c][s]))

    if held == 9:
        return go(goal)

    hot = [(p, u) for p, u in zip(k.pots, timers) if u <= 20]
    raw = [(p, u) for p, u in zip(k.pots, timers) if u > 20]
    earliest = min(timers)
    next_pot = k.pots[timers.index(earliest)]
    if held == 5:
        if not hot:
            if partner != 5 and r.quiet < 12 and r.held < 12:
                return go(next_pot, True)
            return park()
        if partner == 5 and len(hot) == 1 and earliest >= 6:
            action = park()
            if action is not None:
                return action
        p, u = min(hot, key=lambda h: (max(d[h[0]][s], h[1] + 1)
                                        + .12 * k.link[h[0], goal], h[1]))
        if len(hot) == 2 and partner == 5:
            # Account for interaction order when both cooks can reach
            # the same pot on the same step.
            other = min(hot, key=lambda h: max(d[h[0]][q], h[1] + 1) + .1 * d[h[0]][q])
            if other[0] == p and (d[p][q] < d[p][s] or (d[p][q] == d[p][s] and i)):
                p, u = next(h for h in hot if h != other)
        return go(p, u)
    if held == 3:
        if raw:
            p, _ = min(raw, key=lambda h: d[h[0]][s] + 4 * h[1])
            return go(p)
        if partner == 5 or earliest > 10:
            return go(next_pot, True)
        return park()

    # A short wait at the stove costs less than returning with an onion
    # when both pots are already full.
    if remaining <= 20 and hot and (partner != 5 or len(hot) > 1):
        return take(5, plate)
    if partner == 5 and len(hot) == 1 and not r.ready:
        return take(3, onion)
    if len(hot) == 2 or (hot and (earliest <= 8 or partner == 9)):
        return take(5, plate)
    return take(3, onion)


def choose(e, obs, old):
    k, i = e.k, e.role
    if e.active or kind(k) != 1:
        return old(e, obs)
    if not hasattr(e, 'stoves20'):
        r = e.stoves20 = Match()
        r.ready = 0
        r.stations = _stations(k, encode(k, obs)[i])
    r = e.stoves20
    if r.stations is None:
        return old(e, obs)
    z = encode(k, obs)
    r.update(k, z, i)
    r.ready = r.ready + 1 if min(z[4]) == 0 else 0
    # An onion in the other cook's hands with both pots busy is evidence
    # that this partner keeps supplying until we free a stove.
    if (r.n >= 20 and r.error() > .18 and r.tasks >= 2 and z[3 - i] == 3
            and max(z[4]) <= 20 and r.bowls * 75 <= r.n):
        r.mode = True
    if not r.mode:
        return r.sent(old(e, obs))
    if r.ready >= 13 or r.freeze >= 24 or r.held >= 27 or r.quiet >= 26 or r.bowls * 63 > r.n:
        r.mode = False
    if r.mode:
        action = _serve(r, k, z, i, obs['remaining'])
        if action is not None:
            return r.sent(action)
    e.response.reset_motion()
    return r.sent(old(e, obs))
