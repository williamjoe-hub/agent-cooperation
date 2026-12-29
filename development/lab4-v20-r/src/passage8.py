"""A fallback for a long sequence of choke points on an unfamiliar layout."""
from functools import lru_cache
from dynamics import step
from robust import alone, COORDINATED


@lru_cache(128)
def difficult(k):
    """Multiple constrictions; reject disconnected kitchens before path search."""
    if k.bridge or k.ring or any(
        len(k.dist[g]) != len(k.moves)
        for g in k.pots + k.plates + k.onions + k.goals
    ):
        return False
    # Compare a single order's shortest inbound/outbound work with one
    # cook cycle. In compact kitchens, a temporary detour can interrupt a
    # productive assembly line even when the map contains long side rooms.
    direct = min(
        3 * min(k.link[o, p] for o in k.onions)
        + min(k.link[b, p] for b in k.plates)
        + min(k.link[p, x] for x in k.goals)
        for p in k.pots
    )
    if direct <= 20:
        return False
    cuts = 0
    for block in sorted(k.floor):
        todo = [min(k.floor - {block})]
        seen = {block, todo[0]}
        for c in todo:
            for d in (-k.w, k.w, 1, -1):
                p = c + d
                if p in k.floor and p not in seen:
                    seen.add(p)
                    todo.append(p)
        if len(seen) < len(k.floor):
            cuts += 1
            if cuts >= 5:
                return True
    return False


def propose(actor, z, remaining):
    """Called only on stranger turns before the original narrow_route."""
    alt = actor.generic
    if alt.n < 17 or alt.mode >= COORDINATED or alt.error < 0.32:
        return None
    k, i = actor.k, actor.i
    if not difficult(k):
        return None
    block = z[1 - i] // 4
    visible = (z[i], z[i + 2], z[4], z[5])
    plan = getattr(alt, "local", None)
    if not plan or plan[-1][0] != visible:
        moves = alone(k, block, visible, min(118, remaining))
        if not moves:
            return None
        alt.local = plan = []
        t = z
        for a in moves[:28]:
            plan.append(((t[i], t[i + 2], t[4], t[5]), a))
            t, _ = step(k, t, *((4, a) if i else (a, 4)))
        plan.reverse()
    _, action = plan.pop()
    if k.moves[z[i]][action] // 4 == block:
        plan.clear()
        return None
    return action

