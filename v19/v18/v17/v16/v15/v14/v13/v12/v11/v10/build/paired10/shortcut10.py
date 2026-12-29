"""Cross-wall onion relay for unfamiliar connected kitchens.

The caller is Responder.policy after the existing action has been selected.
Only per-episode flags and purely geometric caches are used.
"""
from functools import lru_cache


@lru_cache(128)
def _counters(k):
    if k.ring or k.bridge or k.feed:
        return ()
    if any(len(v) != len(k.moves) for v in k.dist.values()):
        return ()
    bridge = tuple(c for c in k.counters
                   if sum(c + d in k.floor for d in (-k.w, k.w, -1, 1)) >= 2)
    direct = min(k.link[o, p] for o in k.onions for p in k.pots)
    relay = min((k.link[o, c] + k.link[c, p]
                 for o in k.onions for c in bridge for p in k.pots), default=999)
    return bridge if direct >= 7 and relay + 2 <= direct else ()


def propose(a, z, rem, unused):
    if not a.unseen or rem < 26 or a.acc < 12 or min(a.scores) < 0.17 * a.acc:
        return None
    k, i = a.k, a.i
    options = _counters(k)
    if not options or getattr(a, 'halt10', False):
        return None
    s, q, h, v, ts, it = z[i], z[1-i], z[2+i], z[3-i], z[4], z[5]
    d, loose = k.dist, dict(it)
    if getattr(a, 'sent10', None):
        c, expires = a.sent10
        if c not in loose:
            if h == 3:
                a.halt10 = True
            a.sent10 = None
        elif rem < expires:
            a.halt10 = True
            return None
        elif h == 1:
            # Avoid immediately reclaiming our own offer.
            if max(ts) > 21 or sum(max(0, t-20) for t in ts) > 1:
                jobs = k.onions
            elif min(ts) <= 20:
                jobs = k.plates
            else:
                return 4
            dest = min(jobs, key=lambda c: d[c][s])
            return k.first[dest][s]
        else:
            return None
    if h != 3 or v != 1 or min(ts) <= 20 or 3 in loose.values():
        return None
    direct = min(d[p][s] for p in k.pots)
    if direct < 5:
        return None
    supply = min(d[o][q] for o in k.onions)
    candidates = []
    for c in options:
        ours, theirs = d[c][s], d[c][q]
        if c in loose or ours > 5 or theirs > min(max(ours + 4, 6), supply):
            continue
        if ours + theirs >= direct + 3:
            continue
        for p in k.pots:
            leg = k.link[c, p]
            if d[p][q] + 2 > d[p][s] or direct - ours - leg < 2:
                continue
            finish = max(ours, theirs) + leg + 0.35 * ours
            if finish < direct + 1:
                candidates.append((finish, c))
    if not candidates:
        return None
    c = min(candidates)[1]
    move = k.first[c][s]
    if move == 5:
        a.sent10 = (c, rem - 9)
    return move


def adjust(a, z, remaining, previous):
    move = propose(a, z, remaining, previous)
    if move is None or move == previous:
        return previous
    a.last = a.generic.last = move
    a.generic.plan.clear()
    a.generic.solo.clear()
    a.reference.prev = None
    a.reference.plan.clear()
    a.bridge.clear()
    return move
