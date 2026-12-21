"""Joint allocation on a connected kitchen under uncertain teammate behaviour.

Models and action queues belong to one Responder (one episode). Only pure
predictions and trajectory searches are memoized. A plan's first event may
be followed for several ticks, but changes of hand, pot, or counter cancel it.
"""
from functools import lru_cache
from cross import predict
from dynamics import step
from forecast11 import learn,profile as estimate,model,bucket
from team import _choices, _progress


@lru_cache(32768)
def _agreement(k, i, z, actions, profile):
    """Compare the partner's effect under a proposed pair and its own policy."""
    j = 1 - i
    other = model(k,z,j,profile[bucket(z,j)])
    proposed, _ = step(k, z, *actions)
    if actions[j] == other:
        return proposed, 0
    pair = (other, actions[1]) if i else (actions[0], other)
    actual, _ = step(k, z, *pair)
    if actual[j] // 4 != proposed[j] // 4:
        return proposed, 1
    if actual[j + 2] != proposed[j + 2]:
        return proposed, 2
    return proposed, 0.5 if actual[j] != proposed[j] else 0


@lru_cache(16384)
def _events(k, i, state, profile):
    out = []
    for child, delivered, moves in _choices(k, state):
        if len(moves) > 24:
            continue
        z = state
        penalty = 0
        for pair in moves:
            z, disagreement = _agreement(k, i, z, pair, profile)
            penalty += disagreement
        out.append((child, delivered, moves, penalty))
    return tuple(out)


@lru_cache(8192)
def _allocate(k, i, state, profile, option, horizon, closing=False,strength=1.):
    # Rank full pairs of jobs, discounting discrepancies later in the schedule.
    fringe = [(state, 0, 0, (), 0)]
    best = -1e8
    answer = ()
    seen = {state: 0}
    for _ in range(20):
        ranked = {}
        for z, t, orders, first, penalty in fringe:
            weight = 0.45 + 1.4 * max(0, 1 - t / 10)
            for child, n, moves, loss in _events(k, i, z, profile):
                eta = t + len(moves)
                delivered = orders + n
                cost = penalty + strength * weight * loss
                merit = delivered * 32 - eta - cost
                gain = merit + 3.6 * _progress(k, child, option)
                if closing:
                    # Only reward dishes that actually reach the service counter
                    # before closing. Prefer early service with fewer conflicts.
                    if n and eta <= horizon:
                        final = delivered * 80 - eta - 0.2 * cost
                        if final > best:
                            best, answer = final, first or moves
                    if eta >= horizon:
                        continue
                if eta >= horizon:
                    gain -= 0.3 * (eta - horizon)
                    if gain > best:
                        best, answer = gain, first or moves
                elif seen.get(child, -1e8) < merit:
                    seen[child] = merit
                    ranked[child] = (
                        gain, (child, eta, delivered, first or moves, cost)
                    )
        if not ranked:
            break
        fringe = [p[1] for p in sorted(ranked.values(), key=lambda p: -p[0])[:5]]
    return answer


def mixed(a,z,h,call,m):
    learn(a,z)
    i,k=a.i,a.k
    er=min(a.err[:3])/max(1,a.mass)
    if a.mass<10 or er<.14 or h<12:
        a.queue11.clear()
        a.past11=call(a,z,h)
        return a.past11
    if a.queue11:
        u,b=a.queue11[-1]
        if u[i]!=z[i] or u[2:]!=z[2:] or k.moves[z[i]][b]//4==z[1-i]//4:a.queue11.clear()
    if not a.queue11:
        pr=estimate(a,.12)
        dur,weight=[(55,1.),(50,.35),(53,2.6),(73,1.3),(42,1.4)][m-60]
        path=_allocate(k,i,z,pr,a.generic.option,min(h,dur),h<=dur,weight)
        if path:
            u=z
            for p in path[:6]:
                a.queue11.append((u,p[i]))
                u,_=step(k,u,*p)
            a.queue11.reverse()
    if not a.queue11:
        a.past11=call(a,z,h)
        return a.past11
    a.reset_motion()
    a.past11=a.last=a.generic.last=a.queue11.pop()[1]
    return a.past11
