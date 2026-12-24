"""Short routes that keep narrow passageways clear for an unpredictable partner."""
from functools import lru_cache
from robust import STATIC, COORDINATED

@lru_cache(128)
def corridor(k):
    """Return 0 in open/disconnected kitchens, 1 for rings and 2 for choke points."""
    if k.bridge or any(len(k.dist[g]) != len(k.moves) for g in k.pots + k.goals + k.plates + k.onions):
        return 0
    if k.ring:
        return 1
    # Removing a tile splits the walkable area when passage through it is compulsory.
    for block in sorted(k.floor):
        seen = {block}
        todo = [next(iter(k.floor - seen))]
        seen.add(todo[0])
        for p in todo:
            for delta in (-k.w,k.w,1,-1):
                q = p + delta
                if q in k.floor and q not in seen:
                    seen.add(q)
                    todo.append(q)
        if len(seen) < len(k.floor):
            return 2
    return 0

def protect(actor,z,mode='guard'):
    alt = actor.generic
    if not actor.special or alt.mode >= COORDINATED or alt.n < 16:
        return None
    layout = corridor(actor.k)
    if not layout:return None
    if mode == 'pinch' and layout != 2:return None
    if alt.error <= (0.38 if layout==1 else (0.27 if mode=='early' else 0.345)):return None
    if mode == 'careful' and (alt.moves/alt.n > 0.88 and alt.changes/alt.n > 0.09):return None
    if mode == 'stall' and alt.wait < 6 and alt.repeats < 1 and not getattr(actor,'blocking',0):return None
    previous = alt.mode
    alt.mode=STATIC
    alt.plan,alt.solo=getattr(actor,'traffic_route',([],[]))
    action = alt.choose(z,401-alt.n)
    actor.traffic_route=(alt.plan.copy(),alt.solo.copy())
    actor.blocking= max(getattr(actor,'blocking',0)-1,0) if alt.wait<6 and alt.repeats<1 else 14
    alt.mode=previous
    return action
