"""Short-ring joint allocation under uncertain teammate behaviour.

Models and action queues belong to one Responder (one episode). Only pure
predictions and trajectory searches are memoized. A plan's first event may
be followed for several ticks, but changes of hand, pot, or counter cancel it.
"""
from functools import lru_cache
from cross import predict
from dynamics import step
from service8 import anticipate
from team import _choices, _progress


@lru_cache(32768)
def _agreement(k, i, z, actions, profile):
    """Compare the partner's effect under a proposed pair and its own policy."""
    j = 1 - i
    other = anticipate(k, z, j, profile)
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


@lru_cache(8192)
def _stock(k, i, state, profile):
    # Put a spare ingredient on the central shelf while the partner follows
    # its preferred route. The shortcut is only useful on the supply arc.
    s = state[i]//4
    if state[2+i]!=3 or s not in (27,28) or k.w!=8: return ()
    if k.onions!=(35,36) or k.pots!=(3,4) or s-8 in dict(state[5]):return ()
    need = sum(max(0,t-20) for t in state[4])
    if need <= int(state[3-i]==3)+sum(v==3 for _,v in state[5]):return ()
    z=state
    moves=[]
    reward=0
    for action in ((5,) if state[i]%4==0 else (0,5)):
        b=anticipate(k,z,1-i,profile)
        pair=(b,action) if i else (action,b)
        z,r=step(k,z,*pair)
        reward+=r
        moves.append(pair)
    if z[2+i]==1: return ((z,reward,tuple(moves),0),)
    return ()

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
def _allocate(k, i, state, profile, option, horizon, mode):
    # Rank full pairs of jobs, discounting discrepancies later in the schedule.
    fringe = [(state, 0, 0, (), 0)]
    best = -1e8
    answer = ()
    seen = {state: 0}
    for _ in range(20):
        ranked = {}
        for z, t, orders, first, penalty in fringe:
            weight = 0.45 + 1.4 * max(0, 1 - t / 10)
            if mode==2: weight*=.16
            elif mode==3: weight*=2.5
            elif mode==4: weight=.08+2.6*max(0,1-t/5)
            elif mode==5: weight=.15+.8*max(0,1-t/15)
            elif mode==6: weight=.0
            more = _stock(k,i,z,profile) if mode in (7,8,9,10) else ()
            for child, n, moves, loss in _events(k, i, z, profile)+more:
                eta = t + len(moves)
                delivered = orders + n
                cost = penalty + weight * loss
                merit = delivered * 32 - eta - cost
                gain = merit + 3.6 * _progress(k, child, option)
                if mode in (8,9,10):
                    count=sum(v==3 and c in (19,20) for c,v in child[5])
                    gain+=count*{8:1.6,9:3.,10:-1.}[mode]
                if mode in (15,16,17,18) and n>0 and eta<=horizon:
                    final=delivered*80-eta-cost*{15:1,16:3,17:.2,18:1}[mode]
                    if final>best:best,answer=final,first or moves
                if mode in (15,16,17,18) and eta>=horizon:continue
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


def recommend(a, z, remaining, mode, ref):
    """Call before Responder.policy observes z. None delegates the turn to V8."""
    return _propose(a, z, remaining, mode)


def _propose(a, z, remaining, mode=1):
    k, i, g = a.k, a.i, a.generic
    if not k.ring or not 8 <= len(k.floor) <= 36 or k.bridge:
        return None
    if g.n < 12 or min(a.scores) < 0.16 * max(1, a.acc):
        return None
    if any(len(paths) != len(k.moves) for paths in k.dist.values()):
        return None
    j = 1 - i
    if not hasattr(a, "models9"):
        a.models9 = [0] * 6
        a.seq9 = []
        a.last9 = None
    if a.last9 is not None and a.last9 == a.prev:
        for style in range(6):
            b = anticipate(k, a.last9, j, style)
            pair = (b, a.last) if i else (a.last, b)
            u, _ = step(k, a.last9, *pair)
            miss = int(u[j] != z[j] or u[j + 2] != z[j + 2])
            a.models9[style] = 0.985 * a.models9[style] + miss
    a.last9 = z
    if g.wait >= 17:
        return None
    q = a.seq9
    if q:
        u, pair = q[-1]
        if (z[i] != u[i] or z[2:] != u[2:] or k.moves[z[i]][pair[i]] // 4 == z[j] // 4
            or mode==11 and u[j]//4!=z[j]//4
            or mode==12 and u[j]//4!=z[j]//4 and u[j]//4 not in {s//4 for s in k.moves[z[j]]}
            or mode==13 and u[j]//4!=z[j]//4 and z[i]//4 in {s//4 for s in k.moves[z[j]]}):
            q.clear()
    if not q:
        style = min(range(6), key=a.models9.__getitem__)
        if mode in (15,16,17,18):
            moves = _allocate(k,i,z,style,g.option,remaining,mode) if remaining <= (38 if mode==18 else 55) else ()
            if not moves: moves = _allocate(k,i,z,style,g.option,min(max(remaining,24),55),1)
        else: moves = _allocate(k, i, z, style, g.option, min(max(remaining, 24), 55), mode)
        u = z
        for m in moves[:2 if mode==14 else 7]:
            q.append((u, m))
            u, _ = step(k, u, *m)
        q.reverse()
    if not q:
        return None
    action = q.pop()[1][i]
    # Keep the legacy predictors current for a later handover.
    g.observe(z)
    if a.prev is not None:
        a.acc = 0.992 * a.acc + 1
        for style in range(3):
            b = predict(k, a.prev, j, style)
            pair = (b, a.last) if i else (a.last, b)
            u, _ = step(k, a.prev, *pair)
            miss = int(u[j] != z[j] or u[j + 2] != z[j + 2])
            a.scores[style] = 0.992 * a.scores[style] + miss
    a.prev = z
    a.last = g.last = action
    g.plan.clear()
    g.solo.clear()
    a.reference.prev = None
    a.reference.plan.clear()
    a.bridge.clear()
    return action
