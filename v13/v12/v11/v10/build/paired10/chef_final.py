"""Small, testable rescue for the cooking side of new split kitchens."""
def react(ep,z,remaining):
    k, i = ep.k, ep.role
    if not ep.response.unseen or not k.bridge or len(k.pots) != 2 or z[i] in k.feed:
        return None
    s, h, mate, pots, items = z[i], z[i+2], z[3-i], z[4], z[5]
    if min(pots) > 20 or h in (5,9):
        return None
    def nearest(cells):
        return k.first[min(cells,key=lambda c:k.dist[c][s])][s] if cells else None
    plates = [c for c, x in items if x == 5 and s in k.dist[c]]
    if plates:
        return nearest(plates) if h == 1 and min(pots) <= 2 else None
    if mate == 5 or max(pots) > 20:
        return None
    if h == 1:
        # Clear just the transfer slots while neither pot can accept an onion.
        return nearest([c for c, x in items if x == 3 and c in k.bridge])
    if h == 3:
        stock = dict(items)
        return nearest([c for c in k.counters if c not in k.bridge and s in k.dist[c] and c not in stock])
    return None
