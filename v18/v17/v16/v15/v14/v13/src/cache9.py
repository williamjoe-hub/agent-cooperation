"""Stage two onions on the shared wall, then cook from its opposite face."""
from functools import lru_cache


@lru_cache(64)
def applies(k):
    return (
        k.w == 9 and k.onions == (9,) and k.plates == (61,)
        and k.pots == (6, 32) and k.goals == (17,)
        and k.floor == {9 * row + col for row in range(1, 6) for col in range(1, 8) if row == 5 or col not in (3, 5)}
    )


def choose(actor, z, remaining, original, guarded=False):
    k, i = actor.k, actor.i
    if actor.unseen or not applies(k) or remaining <= 31:
        return original
    j = 1 - i
    s, other = z[i], z[j]
    hand, partner = z[2 + i], z[2 + j]
    timers, items = z[4], dict(z[5])
    row, col = divmod(s // 4, 9)
    other_row, other_col = divmod(other // 4, 9)
    previous = getattr(actor, "west_previous", None)
    actor.west_previous = z
    if previous is None:
        actor.west_stall = 0
        actor.west_received = False
    else:
        actor.west_stall = actor.west_stall + 1 if s // 4 == previous[i] // 4 else 0
        if previous[j + 2] == 1 and partner == 3 and other_col == 4:
            actor.west_received = True

    # Do not disturb a partner reliably handled by the existing action table.
    if guarded and (actor.acc < 14 or min(actor.scores) < 0.20 * actor.acc):
        return original
    if actor.acc < 6 or actor.west_stall >= 3:
        return original
    if actor.acc > 20 and min(actor.scores) < 0.15 * actor.acc:
        return original
    if hand not in (1, 3) or max(timers) <= 20:
        return original
    if min(timers) <= 12 and partner != 5 and not actor.west_received:
        return original

    # The upper counter is closest to the dispenser, but the bottom two
    # give a much shorter trip to the central stove from the opposite side.
    relay = (30, 39, 21, 12)
    stored = [c for c in relay if items.get(c) == 3]
    needed = sum(max(0, t - 20) for t in timers) - int(partner == 3)
    if col <= 2:
        if partner == 1 and other_col < 3 and other_row < row and hand == 1:
            return original
        if hand == 1:
            if len(stored) >= needed or row >= 5 and stored and timers[1] > 20:
                return original
            goal = 9
        elif len(stored) < min(needed - 1, 2) and row < 5:
            goal = next((c for c in relay if c not in items), None)
        elif timers[1] > 20:
            goal = 32
        else:
            return original
    elif (col == 4 or row == 5 and col <= 5) and timers[1] > 20:
        goal = 32 if hand == 3 else min(
            stored, key=lambda c: k.dist[c][s] + k.link[c, 32], default=None
        )
    else:
        return original

    if goal is None:
        return original
    action = k.first[goal][s]
    if action < 4 and k.moves[s][action] // 4 == other // 4:
        alt = k.detour(s, other // 4, goal)
        return alt if alt >= 0 else original
    return action

