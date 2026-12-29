"""Reserve blind alleys leading to stations that have no second approach.

An empty-handed cook who leaves an oven can become trapped when the other
cook, already carrying an ingredient, enters the same one-cell-wide aisle.
Keep the junction clear early enough for the approaching cook to get in.
"""
from functools import lru_cache

from dynamics import encode
from work13 import area, enact


@lru_cache(128)
def aisles(k):
    offsets = (-k.w, k.w, 1, -1)
    links = {p: [p+d for d in offsets if p+d in k.floor] for p in k.floor}
    result = []
    for end in sorted(k.floor):
        if len(links[end]) != 1:
            continue
        chain = [end]
        mouth = links[end][0]
        while len(links[mouth]) == 2:
            nxt = next(t for t in links[mouth] if t != chain[-1])
            chain.append(mouth)
            mouth = nxt
        if len(chain) < 2 or len(links[mouth]) < 3:
            continue
        depth = {p: j for j, p in enumerate(reversed(chain), 1)}
        stations = {}
        for obj in k.pots + k.plates + k.goals:
            faces = [obj + d for d in offsets if obj + d in k.floor]
            if faces and all(c in depth for c in faces):
                stations[obj] = min(depth[c] for c in faces)
        if stations:
            result.append((mouth, depth, stations))
    return tuple(result)


def reserve(k, z, i, a, parts):
    s, q, h, v, ts = z[i], z[1-i], z[2+i], z[3-i], z[4]
    our, their, dest = s // 4, q // 4, k.moves[s][a] // 4
    d = k.dist
    for mouth, cells, sites in parts:
        depth = cells.get(our, 0)
        if not depth and our != mouth:
            continue
        if not depth and dest not in cells and a != 4:
            continue
        if their in cells and depth >= cells[their]:
            continue
        if depth and (dest not in cells or cells[dest] < depth):
            continue

        # If the alley is occupied, leave a way out. Otherwise only reserve
        # it when the partner has a short path to a station relevant now.
        if their not in cells:
            if v == 9:
                wanted = k.goals
            elif v in (3, 5):
                wanted = tuple(c for c, t in zip(k.pots, ts) if (t > 20) == (v == 3))
            else:
                wanted = (k.onions if max(ts) > 20 else ()) + (
                    k.plates if min(ts) <= 20 and h != 5 else ()
                )
            if not wanted:
                continue
            nearest = min(d[x][q] for x in wanted)
            targets = [p for p in wanted if p in sites and d[p][q] <= nearest + 1]
            if not targets:
                continue
            p = min(targets, key=lambda p: d[p][q])
            if d[p][q] > 2 * sites[p] + 3:
                continue

        if depth:
            if a == 5 and h != 1:
                continue
            exit_cell = mouth if depth == 1 else next(u for u,t in cells.items() if t == depth - 1)
            return (-k.w, k.w, 1, -1).index(exit_cell - our)

        # Give preference to an open side branch outside the partner's reach.
        choices = []
        for b, t in enumerate(k.moves[s][:4]):
            c = t // 4
            if c in (our, their) or c in cells:
                continue
            close = any(u // 4 == c for u in k.moves[q][:4])
            degree = sum(u // 4 != c for u in k.moves[t][:4])
            choices.append((close, -degree, b))
        return min(choices)[-1] if choices else 4


def choose(e, obs, old):
    k = e.k
    if e.active or not e.response.unseen or area(k) != 3:
        return old(e, obs)
    parts = aisles(k)
    a = old(e, obs)
    if not parts:
        return a
    b = reserve(k, encode(k, obs), e.role, a, parts)
    return a if b is None or a == b else enact(e, b)

