"""One optional holding slot permits production and pickup in opposite orders."""

from functools import lru_cache
from operator import itemgetter
from swarmteam import walk
from dynamics import encode
from transfer8 import Team as Previous, realized


@lru_cache(2048)
def make(k, s, bowl):
    first, at = walk(k, s, k.plates[0] if bowl else k.onions[0])
    rows = []
    for b in k.bridge:
        nxt, x = walk(k, at, b)
        path = first + nxt
        rows.append((b, path, len(path), x))
    return rows


@lru_cache(2048)
def consume(k, t, b, bowl):
    right, x = walk(k, t, b)
    rows = []
    for j, p in enumerate(k.pots):
        serve, y = walk(k, x, p)
        finish = ()
        if bowl:
            finish, y = walk(k, y, k.goals[0])
        rows.append((j, right, serve, finish, y))
    return rows


@lru_cache(12)
def buffer(k, feed, width=110):
    s = next(q for q, d in k.dist[k.onions[0]].items() if d == 1 and q in k.feed)
    t = next(q for q, d in k.dist[k.bridge[0]].items() if d == 1 and q not in k.feed)
    beam = [(0, 0, s, t, 0, 0, (), None, None, 0)]
    best = (0, 0, None)
    for depth in range(94):
        pool = {}
        for a, c, s, t, v, w, slots, held, prefix, n in beam:
            links = dict(slots)
            # Consume a reservation, deliver into the new one, or hold the new one.
            # The supply side may drop only after the previous item has left.
            tasks = []
            if held:
                # Flush an existing slot before the next supply trip.
                bowl, b, ready = held
                for j, right, serve, finish, y in consume(k, t, b, bowl):
                    old = w if j else v
                    if (old >= 3) != bowl:
                        continue
                    got = max(c + len(right), ready + feed)
                    end = got + len(serve)
                    if bowl:
                        end = max(end, old) + len(finish)
                        new = 0
                    else:
                        new = old + 1 if old != 2 else end + 20
                    if end > 400:
                        continue
                    i1, i2 = (v, new) if j else (new, w)
                    n2 = n + bowl
                    retain = tuple((p, u) for p, u in slots if p != b and u > a)
                    if got >= a:
                        retain += ((b, got),)
                    node = prefix, ((), right, serve, finish, a, got, end, b)
                    if n2 > n and (n2, -end) > best[:2]:
                        best = n2, -end, node
                    beam.append((a, end, s, y, i1, i2, retain, None, node, n2))
            for dish in (False, True):
                if dish and (max(v, w) < 2 or held and held[0]):
                    continue
                if not dish and min(v, w) >= 3:
                    continue
                for b, left, d, x in make(k, s, dish):
                    if held and b == held[1]:
                        continue
                    placed = max(a + d, links.get(b, 0) + 1 - feed)
                    if placed >= 400:
                        continue
                    sample = (dish, b, placed)
                    tasks.append((placed, x, left, sample, held))
                    if held:
                        tasks.append((placed, x, left, held, sample))
                    if held is None and depth > 0 and min(v, w) < 3 and a <= c + 6:
                        tasks.append((placed, x, left, None, sample))
            for placed, x, left, use, pending in tasks:
                if use:
                    bowl, b, oldtime = use
                    serving = consume(k, t, b, bowl)
                else:
                    b = None
                    serving = [(-1, (), (), (), t)]
                for j, right, serve, finish, y in serving:
                    if j < 0:
                        i1, i2, n2 = v, w, n
                        end = got = c
                    else:
                        old = w if j else v
                        if (old >= 3) != bowl:
                            continue
                        got = max(c + len(right) if depth else 0, oldtime + feed)
                        end = got + len(serve)
                        if bowl:
                            end = max(end, old) + len(finish)
                            new = 0
                        else:
                            new = old + 1 if old != 2 else end + 20
                        i1, i2 = (v, new) if j else (new, w)
                        n2 = n + bowl
                    if end > 400:
                        continue
                    # Rank production and pickup jointly, with a penalty for unfinished pots.
                    rank = max(placed + 5, end) + 0.32 * (placed + end)
                    rank += 0.15 * (max(0, i1 - end) + max(0, i2 - end)) - 1.5 * n2
                    key = (
                        x,
                        y,
                        min(3, i1),
                        min(3, i2),
                        pending[:2] if pending else None,
                    )
                    q = pool.get(key)
                    if q and q[0] <= rank:
                        continue
                    retain = tuple((p, u) for p, u in slots if p != b and u > placed)
                    if b and got >= placed:
                        retain += ((b, got),)
                    node = prefix, (left, right, serve, finish, placed, got, end, b)
                    if n2 > n and (n2, -end) > best[:2]:
                        best = n2, -end, node
                    pool[key] = (
                        rank,
                        (placed, end, x, y, i1, i2, retain, pending, node, n2),
                    )
        if not pool:
            break
        # Scheduling one deposit or withdrawal alone does not advance demand.
        # Keep records at comparable numbers of actual jobs by tier.
        normal = []
        hold = []
        for _, v in sorted(pool.values(), key=itemgetter(0)):
            out = normal if v[7] is None else hold
            if len(out) < width // 2:
                out.append(v)
            if len(normal) + len(hold) >= width:
                break
        beam = normal + hold
    q = best[-1]
    parts = []
    while q:
        q, item = q
        parts.append(item)
    return tuple(reversed(parts))


def pipeline(k, state, h):
    feed = int(state[1] in k.feed)
    plan = buffer(k, feed)
    if not plan:
        return ()
    _, _, _, _, _, got, _, b = plan[0]
    travel, _ = walk(k, state[feed], k.onions[0])
    if state[2 + feed] == 3:
        travel = ()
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
    return tuple(zip(two, one) if feed else zip(one, two))[:h]


@lru_cache(128)
def candidate(k, z, path, opt):
    q = pipeline(k, z, 399)
    if q and realized(k, z, q, 399, opt) > realized(k, z, path, 399, opt):
        return q
    return path


class Team(Previous):
    def pair(self, obs):
        if (
            self.k is not None
            and self.start == 0
            and obs["step"] == 1
            and len(self.actions) > 1
        ):
            k = self.k
            if (
                k.bridge
                and len(k.pots) == 2
                and len(k.onions) == len(k.plates) == len(k.goals) == 1
            ):
                z = encode(k, obs)
                i = int(z[1] in k.feed)
                if z[2 + i] in (1, 3) and z[3 - i] == 1 and z[4:] == ((23, 23), ()):
                    self.actions = self.actions[:1] + candidate(
                        k, z, self.actions[1:], self.option
                    )
        return super().pair(obs)
