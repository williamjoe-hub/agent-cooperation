"""Candidate guard for a separated feeder. No map names or seeds."""

def plate_guard(k, z, i, special, limit=0):
    s = z[i]
    if (not special or not k.bridge or s not in k.feed or
            z[i + 2] != 1 or z[3 - i] in (5, 9) or min(z[4]) > limit):
        return None
    stock = dict(z[5])
    if any(stock.get(b) == 5 for b in k.bridge) or all(b in stock for b in k.bridge):
        return None
    deficit = sum(max(t - 20, 0) for t in z[4])
    onions = sum(stock.get(b) == 3 for b in k.bridge) + (z[3 - i] == 3)
    if onions < deficit:
        return None
    target = min((p for p in k.plates if s in k.dist[p]),
                 key=lambda p: k.dist[p][s], default=None)
    if target is None:
        return None
    if limit in (1,2) and (z[3-i] != 1 or min(z[4]) != 0 or
                     any(k.dist[c][s]<k.dist[target][s] for c in k.onions if s in k.dist[c])):
        return None
    if limit==2 and k.dist[target][s]>2:
        return None
    return k.first[target][s]
