"""Restore independent motion after a long stall in a ring kitchen."""
from robust import alone
from dynamics import step


def recover(actor, state, remaining, prior):
    """Route around the other cook until their work restarts, then return control."""
    k, i = actor.k, actor.i
    if not k.ring or k.bridge or (not actor.unseen and not 12 <= len(k.floor) <= 16):
        return prior(actor, state, remaining)
    j = 1-i
    if not hasattr(actor, "ring_prev12"):
        actor.ring_wait12 = 0
        actor.ring_route12 = []
        actor.ring_alone12 = False
        actor.ring_prev12 = state
    old, actor.ring_prev12 = actor.ring_prev12, state
    progress = old[4] != state[4]
    before, now = old[2+j], state[2+j]
    if (before == 3 and now != 3 and progress) or (before == 5 and now == 9):
        actor.ring_alone12 = False
        actor.ring_route12.clear()
    actor.ring_wait12 = 0 if progress else actor.ring_wait12 + 1
    if actor.ring_wait12 >= 28:
        actor.ring_alone12 = True
    if not actor.ring_alone12 or remaining <= 12:
        return prior(actor, state, remaining)
    current = state[i], state[2+i], state[4], state[5]
    queue = actor.ring_route12
    if queue and queue[-1][0] != current:
        queue.clear()
    block = state[j] // 4
    if not queue:
        actions = alone(k, block, current, min(remaining, 155))
        if not actions:
            actor.ring_alone12 = False
            actor.ring_wait12 = 0
            return prior(actor, state, remaining)
        z = state
        for action in actions:
            queue.append(((z[i], z[2+i], z[4], z[5]), action))
            z, _ = step(k, z, *((4, action) if i else (action, 4)))
        queue.reverse()
    move = queue.pop()[1]
    if k.moves[state[i]][move] // 4 == block:
        queue.clear()
        return prior(actor, state, remaining)
    actor.reset_motion()
    actor.last = actor.generic.last = move
    return move

