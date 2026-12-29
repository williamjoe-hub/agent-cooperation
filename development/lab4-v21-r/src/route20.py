"""Repair time-sensitive schedule transitions after swapping the two cooks."""

from functools import lru_cache
from itertools import zip_longest
from transfer8 import edges
from compose19 import Team as Prior, eligible, encode, realized, area, step, key, canon
import compose18, compose19


def ensemble(k):
    # Reuse only the graph the preceding planner constructed on this layout.
    return (compose19 if area(k) in (1, 2) else compose18).ensemble(k)


def repair(k, z, p, targets):
    """Align endpoint inventories with the plan in physical player order.

    When a shelf changes hands on one tick, player zero acts before player
    one. Swapping the two roles may require dropping an obsolete pickup or
    delaying the receiving interaction until the following tick.
    """
    out = []
    for i, (a, b) in enumerate(p, 1):
        hand = targets.get(i)
        v, _ = step(k, z, a, b)
        if hand and v[2:4] != hand:
            if z[2:4] == hand and a >= 4 and b >= 4:
                continue
            if a == b == 5:
                for alt in ((5, 4), (4, 5)):
                    u, _ = step(k, z, *alt)
                    if u[2:4] == hand:
                        v = u
                        a, b = alt
                        break
                else:
                    u, _ = step(k, v, 5, 4)
                    if u[2:4] == hand:
                        out.append((5, 5))
                        v = u
                        a, b = 5, 4
        out.append((a, b))
        z = v
    return tuple(out)


def retime(k, z, path):
    # The original order of visits defines acyclic constraints. Each cell can
    # be entered when its last occupant leaves it, but a station used twice in
    # one tick must be used by the first cook first.
    stacks = [[], []]
    vacated = {}
    used = {}
    ready = {p: t for p, t in zip(k.pots, z[4]) if t <= 20}
    dirs = (-k.w, k.w, 1, -1)
    for a, b in path:
        v, _ = step(k, z, a, b)
        if a < 4 and k.moves[z[0]][a] != v[0] or b < 4 and k.moves[z[1]][b] != v[1]:
            return path
        old = (z[0] // 4, z[1] // 4)
        new = (v[0] // 4, v[1] // 4)
        order = (1, 0) if new[0] == old[1] else (0, 1)
        for i in order:
            act = b if i else a
            if act == 4:
                continue
            out = stacks[i]
            if act == 5:
                if v[2 + i] == z[2 + i]:
                    continue
                c = old[i] + dirs[z[i] % 4]
                low, peer = used.get(c, (0, 0))
                t = max(len(out), low + int(peer > i))
                if c in k.pots:
                    if z[2 + i] == 5:
                        t = max(t, ready.pop(c, 0))
                    if z[2 + i] == 3 and z[4][k.pots.index(c)] == 21:
                        ready[c] = t + 20
                used[c] = t, i
            elif old[i] != new[i]:
                t = max(len(out), vacated.get(new[i], 0))
                vacated[old[i]] = t
            elif z[i] == v[i]:
                continue
            else:
                t = len(out)
            if t > len(out):
                out.extend([4] * (t - len(out)))
            out.append(act)
        z = v
    left, right = stacks
    return tuple(zip_longest(left, right, fillvalue=4))


@lru_cache(128)
def upgrade(k, z, h, opt, path):
    idx, links, times, policy = ensemble(k)
    C = canon(k, -1)
    best = realized(k, z, path, h, opt)
    state = z
    n = 0
    sol = []
    frontier = []
    seen = {}

    def consider(state, t, n, p):
        sig, f = key(C, state)
        j = (sig, f, n)
        if seen.get(j, 500) <= t:
            return
        seen[j] = t
        q = idx.get(sig)
        if q is not None and 0 < best + 1 - n < len(times):
            eta = t + int(times[best + 1 - n, q])
            if eta <= h + 4:
                sol.append((eta, t, q, best + 1 - n, f, state, p))
        if t < h - 37:
            frontier.append((state, t, n, p))

    # Branch at each interaction on the incumbent schedule. Four extra ticks
    # allow a slightly late candidate to qualify for subsequent retiming.
    for t, (a, b) in enumerate(path[:h]):
        if not t or 5 in path[t - 1]:
            consider(state, t, n, path[:t])
        state, d = step(k, state, a, b)
        n += d
    for j, (s, t, n, p) in enumerate(frontier):
        if j >= 320:
            break
        for u, d, moves in edges(k, s, True):
            consider(u, t + len(moves), n + d, p + moves)
    if not sol:
        return path
    states = list(idx)
    tried = set()
    count = 0
    for _, t, q, x, f, u, prefix in sorted(sol):
        out = []
        targets = {}
        while x > 0 and len(out) < h - t + 4:
            j = policy[x][q]
            if j >= len(links):
                break
            q, d, p, w = links[j]
            if not p:
                break
            out.extend(((b, a) for a, b in p) if f else p)
            f ^= w
            x -= d
            targets[len(out)] = states[q][3:1:-1] if f else states[q][2:4]
        if x <= 0:
            tag = prefix + tuple(out)
            if tag in tried:
                continue
            tried.add(tag)
            candidate = prefix + repair(k, u, out, targets)
            if len(candidate) <= h and realized(k, z, candidate, h, opt) > best:
                return candidate
            candidate = retime(k, z, candidate)
            if len(candidate) <= h and realized(k, z, candidate, h, opt) > best:
                return candidate
            count += 1
            if count >= 9:
                break
    return path


class Team(Prior):
    def pair(self, obs):
        t = obs["step"]
        if (
            t == 23
            and self.k is not None
            and self.start == 0
            and t < len(self.actions)
            and eligible(self.k)
        ):
            self.actions = self.actions[:t] + upgrade(
                self.k, encode(self.k, obs), 400 - t, self.option, self.actions[t:]
            )
        return super().pair(obs)
