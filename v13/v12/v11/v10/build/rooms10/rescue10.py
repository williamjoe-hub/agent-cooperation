"""Deliver through the east face while an inactive partner blocks the center."""
from cache9 import applies


def propose(actor, z, remaining, strict=True):
    k, i = actor.k, actor.i
    if actor.unseen or not applies(k) or remaining <= 24:
        return None
    s, mate = z[i], z[1-i] // 4
    hand, other = z[2+i], z[3-i]
    before = getattr(actor, 'center_before', None)
    actor.center_before = (mate, other)
    actor.center_count = getattr(actor, 'center_count', 0) + 1 if before == actor.center_before else 0
    if hand != 3 or z[4][1] <= 20:
        actor.east_until = 500
        return None
    cell = s // 4
    if actor.acc < 14 or min(actor.scores) < .2 * actor.acc:
        return None
    if cell in (40, 49) and mate == 31 and actor.center_count >= (7 if strict else 3):
        actor.east_until = remaining - 8
    if getattr(actor, "east_until", 500) > remaining:
        return None
    # South from central approach, pass right through the bottom corridor.
    action = {40: 1, 49: 2, 50: 2, 51: 0, 42: 0, 33: 5 if s % 4 == 3 else 3}.get(cell)
    if action is None or k.moves[s][action] // 4 == mate:
        return None
    return action
