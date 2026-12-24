"""Local recovery for isolated kitchens, called after leaving joint planning."""

def response(ep, z, remaining):
    k, i = ep.k, ep.role
    if not k.bridge:
        return None
    if z[i] not in k.feed:
        # Avoid splitting the last onion between the two pots. Some partners
        # stop supplying if both pots have two onions and no dish is cooking.
        timers = z[4]
        if (len(k.pots) == 2 and z[2 + i] == 3 and z[3 - i] == 1
                and not z[5] and min(timers) > 20 and min(timers) != max(timers)):
            target = k.pots[timers.index(min(timers))]
            return k.first[target][z[i]]
    return None

