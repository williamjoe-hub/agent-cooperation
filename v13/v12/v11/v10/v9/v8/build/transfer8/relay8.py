from functools import lru_cache
from operator import itemgetter
from swarmteam import contacts,walk,utility
@lru_cache(128)
def relay(k, feed, variant):
    """Optimize a sequence of interactions over two asynchronously moving cooks."""
    alpha,beta,gamma,tie,limit=variant
    source = k.onions[0]
    s = next(q for q, d in k.dist[source].items() if d == 1 and q in k.feed)
    t = next(q for q, d in k.dist[k.bridge[0]].items() if d == 1 and q not in k.feed)
    # Track the last pickup from each occupied exchange slot.
    # A bridge can be reused only after its item was collected.
    beam = [(0, 0, s, t, 0, 0, (), None)]
    best = (0, 0, None)
    lag = feed
    for depth in range(88):
        pool = {}
        for a, c, s, t, v, w, pick, prefix in beam:
            if c >= 400:
                continue
            release = dict(pick)
            for bowl in (False, True):
                if bowl and max(v, w) < 3:
                    continue
                if not bowl and min(v, w) >= 3:
                    continue
                for pi, b, left, right, serve, finish, x, y in contacts(k, s, t, bowl):
                    old = w if pi else v
                    if (old >= 3) != bowl:
                        continue
                    placed = max(a + len(left), release.get(b, 0) + 1 - lag)
                    got = max(c + len(right) if depth else 0, placed + lag)
                    end = got + len(serve)
                    if bowl:
                        end = max(end, old) + len(finish)
                        new = 0
                    else:
                        new = old + 1 if old != 2 else end + 20
                    if end > 400:
                        continue
                    i, j = (v, new) if pi else (new, w)
                    d = (depth + 1 - min(i, 3) - min(j, 3)) // 4
                    score = (
                        max(placed, end)
                        + alpha * max(placed,end-14)
                        + beta * (max(0, i - end) + max(0, j - end))
                        - gamma * d
                    )
                    key = (x, y, min(i, 3), min(j, 3), b, (end-placed)//tie if tie else 0)
                    if key in pool and pool[key][0] <= score:
                        continue
                    retain = tuple((p, u) for p, u in pick if p != b and u > placed)
                    if got >= placed:
                        retain += ((b, got),)
                    node = (prefix, (left, right, serve, finish, placed, got, end, b))
                    if bowl and (d, -end) > best[:2]:
                        best = (d, -end, node)
                    pool[key] = (score, (placed, end, x, y, i, j, retain, node))
        if not pool:
            break
        beam = [e[1] for e in sorted(pool.values(), key=itemgetter(0))[:limit]]
    plan = []
    node = best[-1]
    while node:
        node, record = node
        plan.append(record)
    return tuple(reversed(plan))


def hand(k, state, variant):
    feed = int(state[1] in k.feed)
    plan = relay(k, feed, variant)
    if not plan:
        return ()
    _, _, _, _, placed, got, end, b = plan[0]
    travel, _ = walk(k, state[feed], k.onions[0])
    arrival, _ = walk(k, state[1 - feed], b)
    delay = max(len(travel) - 1, len(arrival) - got)
    one = []
    two = []
    for j, (left, right, serve, finish, a, g, c, b) in enumerate(plan):
        if not j:
            left = travel + left[1:]
            right = arrival
        one.extend([4] * (a + delay - len(left) - len(one)))
        one.extend(left)
        two.extend([4] * (g + delay - len(right) - len(two)))
        two.extend(right)
        two.extend([4] * (c + delay - len(serve) - len(finish) - len(two)))
        two.extend(serve)
        two.extend(finish)
    one.extend([4] * (len(two) - len(one)))
    return tuple(zip(two, one) if feed else zip(one, two))[:400]



def solve(k,state,h,opt):
    if not k.bridge:return ()
    variants=[(0.85,.27,1,5,98),(.57,.53,0,7,110),(0.27,.18,0,0,91)]
    return max([hand(k,state,v) for v in variants],key=lambda path:utility(k,state,path))
