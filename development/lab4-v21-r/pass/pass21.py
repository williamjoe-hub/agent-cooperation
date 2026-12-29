"""Clear a stalled handoff by changing the items visible at the pass.

In separated kitchens a cook carrying soup may keep looking for ingredients.
Temporarily stop production, clear the nearest shared slot and hold the
next plate. A surplus plate can also interrupt a supplier's onion run.
"""
from dynamics import encode


class Record:
    def __init__(self):
        self.last = None
        self.held = 0
        self.kind = None

    def update(self, z, i):
        other = z[3 - i]
        self.held = self.held + 1 if self.last == other else 0
        self.last = other


def need(k, z, i, r, mode=None):
    if r.held < 13 or len(k.plates) != 1 or len(k.pots) != 2:
        return
    s, hand, peer, times, loose = z[i], z[i + 2], z[3 - i], z[4], z[5]
    if s in k.feed:
        if peer == 9:
            return 'soup'
    elif (peer == 1 and hand in (1, 5) and 20 < min(times) < 23
          and not any(a == 3 and s in k.dist[b] for b, a in loose)
          and (hand == 5 or any(a == 5 and s in k.dist[b] for b, a in loose))):
        return 'extra'


def assist(k, z, i, r):
    s, hand, peer, times = z[i], z[2 + i], z[3 - i], z[4]
    d, slots = k.dist, dict(z[5])

    def pick(sites):
        return k.first[min(sites, key=lambda c: d[c][s])][s]

    def stocked(item):
        return [c for c, a in slots.items() if item == a and s in d[c]]

    def stash():
        spare = [b for b in k.counters if b not in k.bridge
                 and b not in slots and s in d[b]]
        return pick(spare) if spare else 4

    if r.kind == 'extra':
        if peer != 1 or min(times) <= 20 or hand not in (1, 5) or stocked(3):
            return
        if hand == 5:
            return 4 if (r.held - 13) % 22 < 14 else stash()
        if stocked(5):
            return pick(stocked(5))
        return
    if peer != 9:
        return
    # Alternate between carrying the next item and freeing the pass.
    # A change of the other cook's inventory ends the intervention.
    phase = (r.held - 13) // 11 % 4
    target = 3 if phase == 3 else 5
    occupied = [b for b in k.bridge if b in slots]
    if phase == 2:
        if hand != 1:
            return stash()
        return pick(occupied) if occupied else 4
    if phase == 0:
        if hand != 1:
            return 4
        if occupied:
            return pick(occupied)
    if hand == target:
        return 4
    if hand != 1:
        return stash()
    return pick(stocked(target) + list(k.plates if target == 5 else k.onions))


def choose(e, obs, old):
    k, i = e.k, e.role
    if not k.bridge or not k.feed or not k.onions:
        return old(e, obs)
    r = getattr(e, 'r21', None)
    if r is None:
        r = e.r21 = Record()
    z = encode(k, obs)
    r.update(z, i)
    if not r.kind:
        r.kind = need(k, z, i, r)
    if r.kind:
        action = assist(k, z, i, r)
        if action is not None:
            return action
        r.kind = None
        e.response.reset_motion()
    return old(e, obs)

