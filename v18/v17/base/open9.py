"""Infer whether the partner can be relied on for a complete plate trip."""
from functools import lru_cache
from service8 import anticipate, propose
from dynamics import step


@lru_cache(128)
def rectangle(k):
    if len(k.pots) != 2 or k.feed or k.bridge or len(k.floor) < 15:
        return False
    widths = [x % k.w for x in k.floor]
    heights = [x // k.w for x in k.floor]
    return (max(widths)-min(widths)+1)*(max(heights)-min(heights)+1) == len(k.floor) and all(
        len(k.dist[c]) == len(k.moves) for c in k.first
    )


def adapt(actor, z, remaining):
    k, i = actor.k, actor.i
    if not actor.unseen or actor.acc < 9 or not rectangle(k):
        return None
    if not hasattr(actor, 'sum9'):
        actor.sum9 = [0.] * 6
        actor.num9, actor.x9 = 0, None
    j = 1 - i
    old = actor.x9
    if old is not None:
        for r in range(6):
            b = anticipate(k, old, j, r)
            u, _ = step(k, old, *((b, actor.last) if i else (actor.last, b)))
            actor.sum9[r] = .991 * actor.sum9[r] + int(u[j] != z[j] or u[j+2] != z[j+2])
        actor.num9 = .991 * actor.num9 + 1
    actor.x9 = z
    if actor.num9 <= 6 or min(actor.scores) < .16 * actor.acc:
        return None
    if min(actor.sum9) > .255 * actor.num9:
        return None
    original = actor.service_model
    actor.service_model = min(range(6), key=actor.sum9.__getitem__)
    try:
        return propose(actor, z, remaining)
    finally:
        actor.service_model = original

