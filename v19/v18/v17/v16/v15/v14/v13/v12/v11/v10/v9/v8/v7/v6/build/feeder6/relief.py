"""Faster hand-off recovery for kitchens with long runs of unchanged pots."""
import hatch


def provision(actor, z):
    k, i = actor.k, actor.i
    if len(k.bridge) < 4 or z[i] not in k.feed:
        return None
    prev = getattr(actor, "last_supply", None)
    actor.last_supply = z
    if prev:
        j = 1 - i
        if prev[j + 2] == 9 and z[j + 2] == 1:
            dest = prev[j] // 4 + (-k.w, k.w, 1, -1)[prev[j] % 4]
            if dest in k.goals:
                actor.first_served = True
        actor.unchanged = getattr(actor, "unchanged", 0) + 1 if z[4] == prev[4] else 0
        if actor.unchanged >= 20:
            actor.had_delay = True
    if (getattr(actor, "first_served", False) and getattr(actor, "had_delay", False)
            and getattr(actor, "replenishing", False)):
        actor.relief = True
        # Count unchanged pot timers even if objects change hands repeatedly.
        if z[4] == prev[4]:
            v = list(prev)
            v[3-i] = z[3-i]
            actor.hatch_prev = tuple(v)
            if actor.hatch_delay >= 9:
                actor.hatch_delay = 22
    return hatch.provision(actor, z)
