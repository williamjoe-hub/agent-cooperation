"""Infer a partner model per carried object using recent visible transitions.

In robust.intent, before testing mode >= COORDINATED:
    if mode >= 100:
        return intent(k,z,i,unpack(mode,z[i+2]))
In Robust.observe, just before setting self.prev=z:
    refine(self,z,self.prev,intent)
Only depends on dynamics.step. This module never calls another player.
"""
from functools import lru_cache

from dynamics import step

# Six individual policies and six partner-aware policies.
OPTIONS = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13)
HANDS = (1, 3, 5, 9)


def unpack(mode, hand):
    return ((mode - 100) >> (4 * HANDS.index(hand))) & 15


@lru_cache(49152)
def predictions(k, old, j, intent):
    return tuple(intent(k, old, j, m) for m in OPTIONS)


def refine(actor, z, old, intent):
    k, i, j = actor.k, actor.i, 1 - actor.i
    if k.bridge or not k.ring:
        return
    if old is None:
        actor.global_loss = [0.] * len(OPTIONS)
        actor.loss_by_task = {h: [0.] * len(OPTIONS) for h in HANDS}
        actor.mass = 0
        actor.task_mass = {h: 0 for h in HANDS}
        return
    # Identical predictions need only a single simulation.
    actions = predictions(k, old, j, intent)
    costs = {}
    for b in set(actions):
        pair = (b, actor.last) if i else (actor.last, b)
        u, _ = step(k, old, *pair)
        costs[b] = int(u[j] != z[j] or u[j + 2] != z[j + 2])
    task = old[j + 2]
    actor.mass = .990 * actor.mass + 1
    actor.task_mass[task] = .976 * actor.task_mass[task] + 1
    actor.global_loss = [
        .990 * v + costs[b] for v, b in zip(actor.global_loss, actions)
    ]
    actor.loss_by_task[task] = [
        .976 * v + costs[b] for v, b in zip(actor.loss_by_task[task], actions)
    ]
    if actor.mass < 13 or actor.moves < actor.n * .12:
        return
    # Nine pseudo-observations shrink sparse inventory groups to the pooled model.
    best = []
    for h in HANDS:
        losses = actor.loss_by_task[h]
        scores = [s + 9 * g / actor.mass for s, g in zip(losses, actor.global_loss)]
        best.append(min(range(len(OPTIONS)), key=scores.__getitem__))
    estimate = sum(
        actor.loss_by_task[h][t] for h, t in zip(HANDS, best)
    ) / sum(actor.task_mass.values())
    global_rate = min(actor.global_loss) / actor.mass
    rate = .74 * global_rate + .26 * estimate
    if rate < .285 and rate + .9 / actor.mass < actor.error:
        actor.mode = 100 + sum(OPTIONS[t] << (4 * q) for q, t in enumerate(best))
        actor.error = rate

