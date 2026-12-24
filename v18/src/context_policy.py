"""Pick among offline response tables using discounted transition errors only."""

from functools import lru_cache
import numpy as np
from robust import STATIC, COORDINATED


@lru_cache(2)
def read_tables(file):
    tables = {}
    with np.load(file, allow_pickle=False) as archive:
        for n in [p[5:] for p in archive.files if p.startswith("board")]:
            board = tuple(map(tuple, archive["board" + n].tolist()))
            tag = int(n[0])
            tables.setdefault(board, {})[tag] = tuple(
                archive[k + n] for k in ("key", "a", "q")
            )
    return tables


def assign(actor, z):
    """Update the preferred table just before selecting an action."""
    if not getattr(actor, "variants", None):
        return
    choice = 0
    if actor.acc >= 9 and not actor.special:
        best = min(range(3), key=actor.scores.__getitem__)
        error = actor.scores[best]
        if (
            error < 0.165 * actor.acc
            and error + 0.65 < actor.scores[0]
            and best in actor.variants
        ):
            choice = best
    if choice != getattr(actor, "chosen", 0):
        actor.bridge.clear()
        actor.table = actor.variants[choice] if choice else actor.original
        actor.chosen = choice


@lru_cache(128)
def threshold(k):
    """Consider only connected layouts with a long ring or a short bottleneck."""
    if k.bridge or any(
        len(k.dist[g]) != len(k.moves) for g in k.pots + k.goals + k.plates + k.onions
    ):
        return 1.0
    if k.ring:
        return 0.38 if len(k.floor) >= 12 else 1.0
    cuts = 0
    for block in sorted(k.floor):
        seen = {block}
        todo = [next(iter(k.floor - seen))]
        seen.add(todo[0])
        for p in todo:
            for delta in (-k.w, k.w, 1, -1):
                q = p + delta
                if q in k.floor and q not in seen:
                    seen.add(q)
                    todo.append(q)
        if len(seen) < len(k.floor):
            cuts += 1
    return 0.345 if 0 < cuts <= 4 else 1.0


def narrow_route(actor, z, remaining):
    """Temporarily route around the observed partner tile when prediction is unreliable."""
    alt = actor.generic
    if alt.mode >= COORDINATED or alt.n < 16 or alt.error <= threshold(actor.k):
        return None
    saved = alt.mode
    alt.mode = STATIC
    alt.plan, alt.solo = getattr(actor, "traffic_route", ([], []))
    try:
        action = alt.choose(z, remaining)
        actor.traffic_route = (alt.plan.copy(), alt.solo.copy())
        return action
    finally:
        alt.mode = saved
