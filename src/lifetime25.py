"""Bound work spent tracking temporary beams, then discard unused opening caches."""

import gc
import pair22, swarmteam, team, transfer8, exact
import express25, rapid25

_GROUPS = (
    (team._graph, team._choices, team._progress),
    (
        team._segment,
        team._follow,
        team._deadline,
        team._route,
        team._relay,
        team._approach,
    ),
    (
        swarmteam._potential,
        transfer8.graph,
        transfer8.trade,
        pair22.extras,
        pair22.tables,
        exact.records,
    ),
)


def prepare(e):
    """Install the equivalent response indices before the first observed mismatch."""
    if e.response.unseen and not e.k.bridge:
        express25.enable(e)
        rapid25.enable(e)


def discard(agent, extra=()):
    """Release one group per decision, only when the whole batch has diverged."""
    slots = agent.sessions
    if not slots or slots[0] is None:
        return False
    phase = getattr(slots[0], "release25", 0)
    if phase >= len(_GROUPS) + len(extra):
        return False
    if any(e is None or e.active or e.k.bridge or not e.response.unseen for e in slots):
        return False
    group = _GROUPS[phase] if phase < len(_GROUPS) else (extra[phase - len(_GROUPS)],)
    for f in group:
        f.cache_clear()
    slots[0].release25 = phase + 1
    return True


def call(batch, agent, observations, extra=()):
    """Apply the batch's own cleanup before returning and restore the caller's limits."""
    saved = gc.get_threshold()
    if not saved[0] or not gc.isenabled():
        acts = batch(agent, observations)
        if len(observations) and observations[0]["step"] >= 40:
            discard(agent, extra)
        return acts
    gc.set_threshold(max(24000, saved[0]), saved[1], saved[2])
    try:
        acts = batch(agent, observations)
        if len(observations) and observations[0]["step"] >= 40:
            discard(agent, extra)
        return acts
    finally:
        try:
            a, b, c = gc.get_count()
            if a >= max(1, saved[0] // 3):
                generation = 0 if b < saved[1] else 1 if c < saved[2] else 2
                gc.collect(generation)
        finally:
            gc.set_threshold(*saved)
