"""Offer a held item from a side counter only if the cook behind cannot move past us."""

from dynamics import encode, step
from cross import predict
from robust import journeys
from work13 import area, enact
import aisle25, rapid25, carriage25, through25

MODE = 0


def blocked(k, s, y, goals):
    if not goals:
        return False
    paths = journeys(k, s, y)
    normal = min(k.dist[c].get(s, 100) for c in goals)
    free = min((len(seq) for c in goals for _, seq in paths.get(c, ())), default=100)
    return free >= normal + 4


def handoff(k, z, i, c, turn, withdraw):
    state = z
    j = 1 - i
    h = z[2 + i]
    score = 0
    action = tuple([turn, 5] if turn != 5 else [5]) + (withdraw,) + (4,) * 5
    for m in (0, 1, 2):
        state = z
        for t, a in enumerate(action):
            b = predict(k, state, j, m)
            state, _ = step(k, state, *((b, a) if i else (a, b)))
            if state[2 + j] != 1:
                if state[2 + j] == h and state[2 + i] == 1 and c not in dict(state[5]):
                    score += len(action) - t
                break
    return score


def barter(k, z, i):
    s, q, h, v, timers, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    x, y = s // 4, q // 4
    a, narrow, steps = through25.geometry(k)
    if y not in a[x] or len(a[x]) < 2:
        return
    if len(a[x]) > 2 and (MODE != 3 or y not in narrow):
        return
    if x not in narrow and y not in narrow:
        return
    goals = (
        k.goals
        if h == 9
        else tuple(c for c, t in zip(k.pots, timers) if (h == 3) == (t > 20))
    )
    if not blocked(k, s, y, goals):
        return
    if h == 5 and min(timers) > 12:
        return
    if h == 3 and min(timers) < 7:
        return
    opts = []
    for d, shift in enumerate(steps):
        c = x + shift
        if c not in k.counters or c in dict(it):
            continue
        turn = 5 if d == s % 4 else d
        for cell in a[x]:
            if cell == y:
                continue
            withdraw = steps.index(cell - x)
            if c not in journeys(k, q, cell):
                continue
            value = handoff(k, z, i, c, turn, withdraw)
            if value == 0 and MODE != 1:
                continue
            cleaner = min(k.dist[t][4 * cell] for t in k.onions + k.plates)
            opts.append((-value, cleaner, c, turn, withdraw, cell))
    if opts:
        return min(opts)[2:]


class History:
    def __init__(self):
        self.a = 4
        self.z = None
        self.fixed = self.contact = self.cool = 0
        self.fail = 0
        self.plan = None
        self.passed = self.tried = 0
        self.hit = 0

    def update(self, k, z, i):
        x, y, s, h, v = z[i] // 4, z[1 - i] // 4, z[i], z[2 + i], z[3 - i]
        old = self.z
        self.z = z
        self.cool = max(0, self.cool - 1)
        if old is None:
            return
        if old[2:4] == z[2:4]:
            self.fixed += 1
            self.contact += int(k.moves[old[i]][self.a] // 4 != x)
            self.hit += int(x == old[i] // 4 and y == old[1 - i] // 4)
        else:
            self.fixed = self.contact = self.hit = 0
        if self.plan:
            c, home, move, away, item = self.plan
            if v != 1:
                self.passed += int(v == item)
                self.plan = None
                return
            if x == home and h == item and c not in dict(z[5]):
                if home + (-k.w, k.w, 1, -1)[s % 4] == c:
                    return 5
            if h == 1 and dict(z[5]).get(c) == item and self.cool >= 14:
                if x == home and y != away:
                    return move
                if x == away:
                    return 4
            self.plan = None
            if h == 1 and dict(z[5]).get(c) == item:
                self.fail += 1


def attempt(k, z, i, r, left):
    if area(k) not in (2, 3) or left < 7:
        return
    a = r.update(k, z, i)
    if a is not None:
        return a
    if r.cool or r.fail >= 2 or r.tried >= 4:
        return
    s, q, h, v = z[i], z[1 - i], z[2 + i], z[3 - i]
    if v != 1 or h == 1:
        return
    if MODE == 2 and h != 9:
        return
    fixed = (13, 10, 8, 10, 15, 23)[MODE]
    if r.fixed < fixed or r.hit < fixed // 2 or r.contact < 3:
        return
    solution = barter(k, z, i)
    if not solution:
        return
    c, turn, withdraw, away = solution
    r.tried += 1
    r.plan = (c, s // 4, withdraw, away, h)
    r.cool = 22
    return turn


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e, "barter25"):
        e.barter25 = History()
    r = e.barter25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
