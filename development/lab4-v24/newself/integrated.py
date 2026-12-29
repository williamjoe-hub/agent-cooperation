"""Event scheduling with two independent cooking deadlines.

The geometry-only search is staged across free action ticks.  The only
episode-specific decision is splice(), which validates the entire proposed
continuation by stepping the observed state in physical player order.
"""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from early24 import Team as Prior
from pair22 import area, canon, eligible, encode, key, realized, step
from compose19 import tables


def shape(z):
    a, b = z[4]
    if a > 20 and b > 20:
        return z
    return z[:4] + ((a if a > 20 else 0, b if b > 20 else 0), z[5])


def swap(z):
    return z[1], z[0], z[3], z[2], z[4], z[5]


def skeleton(k):
    """Group transitions witnessing the same travel and material change."""
    C = canon(k, -1)
    graph = {}
    for ids, links, _, policy, _ in tables(k):
        if len(policy) < 2:
            continue
        states = [key(C, shape(z)) for z in ids]
        missing = getattr(policy, 'missing', {})
        for i, (lo, hi) in enumerate(zip(policy.ptr, policy.ptr[1:] + [len(links)])):
            z, left = states[i]
            row = graph.setdefault(z, {})
            for e in range(lo, hi):
                record = links[e]
                j, reward, path = record[:3]
                if not path:
                    continue
                if j >= len(states):
                    if e not in missing:
                        continue
                    v, right = key(C, shape(missing[e]))
                else:
                    v, right = states[j]
                flip = left ^ right ^ bool(len(record) == 4 and record[3])
                old = row.get((v, flip))
                if old and len(old[1]) <= len(path):
                    continue
                if left:
                    path = tuple((b, a) for a, b in path)
                row[v, flip] = reward, path
    if not graph or len(graph) > 18000 or sum(map(len, graph.values())) > 68000:
        return None
    return graph


def progress(z):
    # One completed order accounts for nine productive station interactions.
    n = sum(6 if v == 0 else 2 * (23 - v) for v in z[4])
    for h in z[2:4]:
        n += 8 if h == 9 else int(h != 1)
    for _, h in z[5]:
        n += 8 if h == 9 else 1
    return n


def travel(k, z, y, flip, path):
    """Recover the movement trace and a synchronized interaction pair.

    For a simultaneous shelf transfer, or refilling a just-emptied pot,
    one order of physical players requires an additional interaction.
    """
    a, b = z[2:4]
    u, v, h, g, _, _ = swap(y) if flip else y
    e0, e1 = a != h, b != g
    first = -1
    if e0 and e1 and a != b:
        offsets = (-k.w, k.w, 1, -1)
        if u // 4 + offsets[u % 4] == v // 4 + offsets[v % 4]:
            if a == 1 or (a, b) == (3, 5):
                first = 1
            elif b == 1 or (a, b) == (5, 3):
                first = 0
    # Replace old waits and delayed pickups by the minimum service time.
    moves = tuple((x if x < 4 else 4, y if y < 4 else 4)
                  for x, y in path if x < 4 or y < 4)
    if moves and (not e0 or moves[-1][0] == 4) and (not e1 or moves[-1][1] == 4):
        tail = (5 if e0 else moves[-1][0], 5 if e1 else moves[-1][1])
        moves = moves[:-1] + (tail,)
    else:
        moves += ((5 if e0 else 4, 5 if e1 else 4),)
    return moves, first


# A continuation is described by max(d, ta + a - 19, tb + b - 19),
# where ta and tb are the current cooking clocks in [0, 19].
# Store d, a, b in decreasing significance and a link id in the low bits.
# All retained schedules have duration <= 414 and use fewer than 2**24 links.
INF = np.int64(1 << 61)
AM = np.int64(1023 << 34)
BM = np.int64(1023 << 24)
LINK = (1 << 24) - 1


def compile_graph(k, graph, record):
    index = {s: i for i, s in enumerate(graph)}
    size = len(index)
    groups = defaultdict(lambda: ([], []))
    routes = [None]
    for z, row in graph.items():
        i = index[z]
        a, b = z[4]
        level = progress(z)
        group = groups[level]
        for (y, flip), (reward, path) in row.items():
            j = index.get(y)
            if j is None:
                continue
            inc = progress(y) + 9 * reward - level
            if inc < 0:
                continue
            u, v = y[4]
            take = int(a == 0 and u > 0) + 2 * int(b == 0 and v > 0)
            fire = int(a > 0 and u == 0) + 2 * int(b > 0 and v == 0)
            moves, first = travel(k, z, y, flip, path)
            batch = group[inc == 0]
            dst = j + size * flip
            link = len(routes)
            if record:
                routes.append((dst, reward, take, fire, first, moves))
            batch.append((i, dst, reward, len(moves), take, fire, first, link))
    tiers = []
    for level in sorted(groups, reverse=True):
        parts = []
        for entries in groups.pop(level):
            if not entries:
                parts.append(None)
                continue
            src, dst, r, d, take, fire, first, links = np.asarray(entries, np.int32).T
            origins, local = np.unique(src, return_inverse=True)
            local = local.ravel()
            loc = np.concatenate((local, local + origins.size))
            orig = np.concatenate((origins, origins + size))
            lag = np.concatenate((first == 1, first == 0))
            trip = np.concatenate((links * 2, links * 2 + 1))
            target = np.concatenate((dst, np.where(dst < size, dst + size, dst - size)))
            offset = target - np.tile(r, 2) * (2 * size)
            parts.append((orig, loc, offset, np.tile(d, 2) + lag,
                          np.tile(take, 2), np.tile(fire, 2), lag, trip))
        tiers.append(parts)
    return index, tiers, routes


def relax(tab, base, part, keep):
    if part is None:
        return False
    origins, local, offset, d, take, fire, lag, links = part
    y = tab[base + offset]
    e, slot = np.nonzero(y)
    if not e.size:
        return False
    val = y[e, slot]
    x = local[e]
    t, a, b = val >> 44, (val >> 34) & 1023, (val >> 24) & 1023
    # Loading the third onion resets the corresponding clock to 19.
    f, r = fire[e], take[e]
    t = np.where(f & 1, np.maximum(t, a), t)
    t = np.where(f & 2, np.maximum(t, b), t)
    # A plate may interact only after that clock has reached zero.
    ready = t + 20 + lag[e]
    a = np.where(r & 1, ready, a)
    b = np.where(r & 2, ready, b)
    t = t + d[e]
    a = np.maximum(a, t)
    b = np.maximum(b, t)
    val = (t << 44) + (a << 34) + (b << 24) + links[e]
    sel = t <= 414
    x, val = x[sel], val[sel]
    if not x.size:
        return False
    target = base + origins
    if keep:
        previous = tab[target]
        ix, q = np.nonzero(previous)
        x = np.concatenate((x, ix))
        val = np.concatenate((val, previous[ix, q]))
    count = origins.size
    out = np.zeros((count, tab.shape[1]), np.int64)
    best = np.empty(count, np.int64)
    for j in range(tab.shape[1]):
        if not x.size:
            break
        best.fill(INF)
        np.minimum.at(best, x, val)
        out[:, j] = np.where(best == INF, 0, best)
        # Every remaining row has d at least as large as our winner's.
        # Remove rows that cannot win for any pair of ready times.
        chosen = best[x]
        sel = ((val & AM) < (chosen & AM)) | ((val & BM) < (chosen & BM))
        x, val = x[sel], val[sel]
    if keep and np.array_equal(previous, out):
        return False
    tab[target] = out
    return True


def extend(kernel, previous, levels, width):
    # Allocate a new block for each stage. Never modify a cached result.
    index, tiers, _ = kernel
    n = len(index) * 2
    if previous and not np.any(previous[-1]):
        return previous
    tab = np.zeros(((levels + 2) * n, width), np.int64)
    tab[:2*n, 0] = 1
    if previous:
        tab[n:2*n] = previous[-1]
    if len(previous) >= 2:
        tab[:n] = previous[-2]
    layers = []
    for i in range(levels):
        base = (i + 2) * n
        for main, same in tiers:
            relax(tab, base, main, False)
            if same is not None:
                for _ in range(4):
                    if not relax(tab, base, same, True):
                        break
        row = tab[base:base+n]
        layers.append(row)
        if not np.any(row):
            break
    tab.flags.writeable = False
    return previous + tuple(layers)


def rates(k, graph):
    # Probe four-order continuations. These prices rank optional connections.
    kernel = compile_graph(k, graph, False)
    n = len(graph)
    out = [np.zeros((n, 4), dtype=np.int16)]
    for r in extend(kernel, (), 4, 4):
        present = r != 0
        d = np.where(present, r >> 44, 999)
        a = np.where(present, (r >> 34) & 1023, 999)
        b = np.where(present, (r >> 24) & 1023, 999)
        values = np.stack((d.min(1), a.min(1), b.min(1), np.maximum(a, b).min(1)), axis=1)
        out.append(np.minimum(values[:n], values[n:]).astype(np.int16))
    return np.stack(out) if len(out) == 5 else None


def backward(k,physical,ends,groups):
    offsets=(-k.w,k.w,1,-1)
    pots={p:i for i,p in enumerate(k.pots)}
    shelves=set(k.counters)
    o,bowl,goal=k.onions[0],k.plates[0],k.goals[0]
    def undo(key,c,i):
        hands=[key[0],key[1]]
        tm=key[2]
        items=key[3]
        h=hands[i]
        if c==o:
            if h!=3:return
            hands[i]=1
        elif c==bowl:
            if h!=5:return
            hands[i]=1
        elif c==goal:
            if h!=1:return
            hands[i]=9
        elif c in pots:
            j=pots[c]
            val=tm[j]
            if val==23 and h==9:
                old=0;hands[i]=5
            elif h==1 and val!=23:
                old=21 if val==0 else val+1
                hands[i]=3
            else:return
            tm=(tm[0],old)if j else(old,tm[1])
        elif c in shelves:
            inventory=dict(items)
            if h==1 and c in inventory:hands[i]=inventory.pop(c)
            elif h!=1 and c not in inventory:
                hands[i]=1;inventory[c]=h
            else:return
            items=tuple(sorted(inventory.items()))
        else:return
        return hands[0],hands[1],tm,items
    for j,z in enumerate(physical):
        state=z[2:]
        cells=[s//4+offsets[s%4]for s in z[:2]]
        for i,c in enumerate(cells):
            prior=undo(state,c,i)
            if not prior:continue
            if prior in groups:ends[prior][j]=int(c==goal)
            g=cells[1-i]
            first=undo(prior,g,1-i)
            if first and first in groups:ends[first][j]=int(c==goal)+int(g==goal)


class Motion:
    """Short joint paths between two given pairs of interaction poses."""

    def __init__(self, k):
        C = canon(k, -1)
        poses = sorted(set(C.values()))
        rev = {x: [] for x in poses}
        self.moves = {}
        for s in poses:
            choices = {s: 4}
            for a, b in enumerate(k.moves[s][:4]):
                q = C[b]
                if q not in choices:
                    choices[q] = a
            self.moves[s] = tuple((a, q) for q, a in choices.items())
            for q in choices:
                rev[q].append(s)
        length = max(poses) + 1
        self.D = np.full((length, length), 99, dtype=np.int16)
        self.dist = {}
        for x in poses:
            row, queue = {x: 0}, [x]
            for q in queue:
                for s in rev[q]:
                    if s not in row:
                        row[s] = row[q] + 1
                        queue.append(s)
            self.dist[x] = row
            self.D[list(row), x] = list(row.values())
        self.steps = {}
        self.paths = {}

    def legal(self, s, x, r, interact):
        if r == 0:
            return ((5 if interact else 4, s),) if s == x else ()
        tag = s, x, r
        row = self.steps.get(tag)
        if row is None:
            d = self.dist[x]
            opts = sorted((d[q], a, q) for a, q in self.moves[s] if d[q] < r)
            row = self.steps[tag] = tuple((a, q) for _, a, q in opts)
        return row

    def path(self, s, t, x, y, f, g):
        tag = s, t, x, y, f, g
        if tag in self.paths:
            return self.paths[tag]
        depth = max(self.dist[x][s] + f, self.dist[y][t] + g)
        count = 0

        def search(u, v, n):
            nonlocal count
            if n == 0:
                return ()
            count += 1
            if count > 80:
                return None
            for a, p in self.legal(u, x, n - f, f):
                for b, q in self.legal(v, y, n - g, g):
                    if p // 4 == q // 4 or (p // 4 == v // 4 and q // 4 == u // 4):
                        continue
                    rest = search(p, q, n - 1)
                    if rest is not None:
                        return ((a, b),) + rest
            return None

        route = search(s, t, depth) or search(s, t, depth + 1)
        self.paths[tag] = route
        return route


def connect_states(k, graph, price, keep=6, limit=38000):
    if price is None:
        return graph
    # A station interaction depends on the hands, pots and shelf contents.
    # Revisit its endpoint from a different pair of initial positions.
    net = Motion(k)
    states = list(graph)
    idx = {z: i for i, z in enumerate(states)}
    n = len(states)
    physical = states + [swap(s) for s in states]
    groups, ends = defaultdict(list), defaultdict(dict)
    for i, z in enumerate(states):
        code = z[2:]
        groups[code].append(i)
        for (y, w), (reward, _) in graph[z].items():
            j = idx.get(y)
            if j is not None:
                ends[code][j + w*n] = reward
                ends[physical[i+n][2:]][j + (1-w)*n] = reward
    backward(k, physical, ends, groups)
    a, b, u, v, t0, t1 = np.array([s[:4]+s[4] for s in physical], dtype=np.int16).T
    candidates = []
    for tag, src in groups.items():
        row = ends[tag]
        if not row or len(src) < 2:
            continue
        s = np.asarray(src)
        dest = np.fromiter(row, np.int32)
        reward = np.fromiter(row.values(), np.int16)
        f, g = u[dest] != tag[0], v[dest] != tag[1]
        fire = (((t0[dest] == 0) & (tag[2][0] != 0)).astype(np.int16) +
                2 * ((t1[dest] == 0) & (tag[2][1] != 0)))
        # The two shortest solo paths are an optimistic bound on travel.
        lower = np.maximum(net.D[a[s, None], a[dest]] + f,
                           net.D[b[s, None], b[dest]] + g)
        after = price[4 - reward, dest % n, fire]
        margin = price[4, s, None, 0] - (after + lower)
        active = int(tag[2][0] == 0) + 2 * int(tag[2][1] == 0)
        short = price[2 - reward, dest % n, fire]
        alternative = price[2, s, None, 0] - (short + lower)
        margin = np.maximum(2 * margin, 2 * alternative - 1)
        if active:
            hot = (t0[dest] == 0).astype(np.int16) + 2 * (t1[dest] == 0)
            delay = np.maximum(lower, np.where(active & (~hot), 20, 0))
            busy = np.maximum(delay + after, price[4 - reward, dest % n, hot])
            alternative = price[4, s, None, active] - busy
            margin = np.maximum(margin, 2 * alternative - 1)
        valid = np.where((lower <= 16) & (after < 400), margin, -1000)
        picks = np.argsort(-valid, axis=1, kind='stable')[:, :2*keep]
        for i, start in enumerate(src):
            here = graph[states[start]]
            count = 0
            for q in picks[i]:
                gain = int(valid[i, q])
                if gain < -2:
                    break
                j = int(dest[q])
                old = here.get((states[j % n], j >= n))
                if old and len(old[1]) <= int(lower[i, q]) + 1:
                    continue
                candidates.append((-gain, start, j, int(lower[i, q]), int(reward[q])))
                count += 1
                if count >= keep:
                    break
    result = {s: dict(row) for s, row in graph.items()}
    added = 0
    for _, i, j, _, r in sorted(candidates)[:limit + 18000]:
        if added >= limit:
            break
        x, z, w = states[i], states[j % n], j >= n
        y = physical[j]
        f, g = int(x[2] != y[2]), int(x[3] != y[3])
        if f == g == 0:
            continue
        path = net.path(x[0], x[1], y[0], y[1], f, g)
        if not path:
            continue
        old = result[x].get((z, w))
        if old and len(old[1]) <= len(path):
            continue
        result[x][z, w] = r, path
        if not old:
            added += 1
    return result


def policy_value(rec, a, b):
    return max(rec >> 44, ((rec >> 34) & 1023) + a, ((rec >> 24) & 1023) + b)


def timer(v):
    return v - 19 if v <= 20 else -19


def recover(z, rec, n, routes, layers, horizon):
    path = []
    a, b = z[4]
    while n > 0 and rec and len(path) < horizon:
        link = rec & LINK
        j, r, take, fire, first, moves = routes[link >> 1]
        reverse = link & 1
        lag = int(first == 1 - reverse)
        d = len(moves) + lag
        if reverse:
            size = layers[0].shape[0] // 2
            j = j + size if j < size else j - size
        wait = max(0, (a + 1 + lag - d) if take & 1 else 0,
                   (b + 1 + lag - d) if take & 2 else 0)
        if wait:
            path.extend([(4, 4)] * wait)
        path.extend(((v, u) for u, v in moves) if reverse else moves)
        if lag:
            path.append((5, 4))
        d += wait
        a = 19 if fire & 1 else 23 if take & 1 else max(0, a-d) if a <= 20 else a
        b = 19 if fire & 2 else 23 if take & 2 else max(0, b-d) if b <= 20 else b
        n -= r
        if n <= 0:
            return tuple(path)
        # A transfer may move to another state at the same material level.
        # Select with the actual remaining times after all relaxations.
        best, rec = 1000, 0
        for item in layers[n-1][j]:
            item = int(item)
            if not item:
                break
            value = policy_value(item, timer(a), timer(b))
            if value < best:
                best, rec = value, item
    return ()


def splice(k, z, path, h, opt, kernel, layers):
    index, _, routes = kernel
    C = canon(k, -1)
    best = realized(k, z, path, h, opt)
    if not best:
        return path
    x, count, answer = z, 0, path
    trials = 0
    for t, (a, b) in enumerate(path[:h]):
        if not t or 5 in path[t-1]:
            tag, rev = key(C, shape(x))
            j = index.get(tag)
            if j is not None:
                j += len(index) * int(rev)
                ta, tb = map(timer, x[4])
                for n in range(max(1, best + 1 - count), len(layers) + 1):
                    improved = False
                    for entry in layers[n-1][j]:
                        item = int(entry)
                        if not item:
                            break
                        if t + policy_value(item, ta, tb) > h:
                            continue
                        trials += 1
                        if trials > 12:
                            return answer
                        extra = recover(x, item, n, routes, layers, h-t)
                        if not extra or t + len(extra) > h:
                            continue
                        value = 0
                        u = x
                        for l, r in extra:
                            u, reward = step(k, u, l, r)
                            value += reward
                        if count + value > best:
                            best, answer = count + value, path[:t] + extra
                            improved = True
                            break
                    if not improved:
                        break
        x, reward = step(k, x, a, b)
        count += reward
    return answer


@lru_cache(maxsize=1)
def stage(k, i):
    """Memoize a deterministic computation depending only on static features."""
    if i == 0:
        return skeleton(k)
    old = stage(k, i-1)
    if old is None:
        return None
    if i == 1:
        return old, rates(k, old)
    if i == 2:
        return connect_states(k, *old)
    if i == 3:
        return compile_graph(k, old, True), ()
    kernel, layers = old
    return kernel, extend(kernel, layers, 5, 7)


STEPS = {18: 0, 20: 1, 22: 2, 25: 3, 26: 4, 27: 5, 28: 6, 29: 7, 30: 8, 31: 9}


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        i = STEPS.get(t)
        if (i is not None and self.k is not None and self.start == 0 and
                t < len(self.actions) and area(self.k) in (1, 2, 3) and eligible(self.k)):
            data = stage(self.k, i)
            if i >= 4 and data is not None:
                kernel, layers = data
                if len(layers) > 5 * (i - 4):
                    self.actions = self.actions[:t] + splice(
                        self.k, encode(self.k, obs), self.actions[t:], 400 - t,
                        self.option, kernel, layers)
        return super().pair(obs)

