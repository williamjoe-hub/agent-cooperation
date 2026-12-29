"""One-slot solo dispatch with a moving obstruction, both stoves and local traffic history."""

from pathlib import Path
from collections import Counter
from functools import lru_cache

from brigade24 import Run, BITS, SERVICE, WALL, face, events
from robust import journeys
import numpy as np
import flight24
import lane24


@lru_cache(68000)
def duration(k, s, h, upper, center, stock, orders, block, reserve):
    """Minimum remaining time under a fixed blockage and at most one open shelf."""
    if orders <= 0:
        return 0
    if block in (16, 52) or (block == 10 and orders > 1):
        return 999
    shortest = 999
    for steps, future, target, _ in events(k, s, h, upper, center, stock, block):
        if h == 3 and (stock or reserve) and target in BITS:
            continue
        eta = steps + duration(k, *future, orders - int(target == 17), block, reserve)
        shortest = min(shortest, eta)
    return shortest


def extra_jobs(k, s, h, upper, center, stock, items):
    """Recover dropped plates, soups and loose ingredients."""
    if h != 1:
        return
    paths = journeys(k, s, -1)
    for cell, item in items:
        if item == 3:
            if cell in BITS or max(upper, center) <= 20:
                continue
        elif item == 5:
            if min(upper, center) > 20:
                continue
        elif item != 9:
            continue
        for pose, path in paths.get(cell, ()):
            n = len(path)
            a = upper if upper > 20 else max(0, upper - n)
            b = center if center > 20 else max(0, center - n)
            yield n, (pose, item, a, b, stock), cell, path


def clear_hand(k, z, i):
    s, q = z[i], z[1 - i] // 4
    paths = journeys(k, s, -1)
    occupied = dict(z[5])
    choices = []
    for cell in k.counters:
        if cell in occupied or cell in BITS:
            continue
        for pose, path in paths.get(cell, ()):
            penalty = 3 if pose // 4 == q else 0
            choices.append((len(path) + penalty, cell, path[0]))
    if choices:
        return min(choices)[2]


# Wait at a fork before trying to pass an oncoming cook in the single-file aisle.
SIDESTEP = {
    (46, 47): (0, 2, 1),
    (47, 48): (0, 1),
    (48, 49): (3, 0, 1),
    (49, 48): (0, 1),
    (50, 49): (2, 0, 1),
    (49, 40): (2, 3),
}


@lru_cache(1536)
def retreat(k, s, block, goal):
    if goal == s:
        return 4
    queue = [(s, None)]
    seen = {s}
    for pose, first in queue:
        for action, child in enumerate(k.moves[pose][:4]):
            if child // 4 == block or child in seen:
                continue
            u = action if first is None else first
            if child == goal:
                return u
            seen.add(child)
            queue.append((child, u))


class Guard:
    def __init__(self):
        self.reader = Run()
        self.trust = 0
        self.plans = None
        self.idle = Counter()
        self.cycles = Counter()
        self.visits = Counter()
        self.pairs = Counter()
        self.local = Counter()
        self.fail = Counter()
        self.junction = self.recent = self.stocking = self.far = 0
        self.reserve = self.pause = self.pulse = 0
        self.pickup = self.site = self.haven = None
        self.attempts = Counter()
        self.drift = Counter()
        self.commands = ()

    def watch(self, k, z, i, last):
        old = self.reader.old
        self.reader.watch(k, z, i, last)
        if old is None:
            return
        j = 1 - i
        s, b, h, g = z[i], z[j], z[i + 2], z[j + 2]
        self.reserve = max(0, self.reserve - 1)
        self.pause = max(0, self.pause - 1)
        self.pulse = max(0, self.pulse - 1)
        if not self.pulse or b // 4 != self.site:
            self.haven = self.site = None
        p, q = s // 4, b // 4
        a, r = old[i], old[j]
        if old[i + 2] != h:
            self.commands = ()
            self.pause = self.pulse = 0
            self.reserve = 17 if self.pickup and h == 3 else 0
            self.pickup = self.site = self.haven = None
            self.attempts.clear()
            self.drift.clear()
            self.visits.clear()
            self.pairs.clear()
            self.local.clear()
            self.fail.clear()
        else:
            self.visits[a, r, last] += 1
            self.pairs[a // 4, r // 4, last] += 1
            if self.reader.clash:
                self.fail[a // 4, r // 4, last] += 1
        self.local[p] += 1
        self.drift[p, q] += 1
        if old[2:] != z[2:]:
            self.cycles.clear()
        self.cycles[z] += 1
        if b == r and g == old[j + 2] and not self.reader.clash:
            self.idle[q, g] += 1
        elif r // 4 == q and (g != old[j + 2] or k.moves[r][b % 4] // 4 == q):
            self.idle[q, old[j + 2]] += 1
        if q in (13, 22, 31, 40, 49):
            self.junction = min(32, self.junction + 2)
        else:
            self.junction = max(0, self.junction - 1)
        self.far = self.far + 1 if q == 15 else max(0, self.far - 1)
        self.recent = 7 if self.reader.clash >= 2 else max(0, self.recent - 1)
        self.stocking = max(0, self.stocking - 1)

    def obstacle(self, z, i):
        p, q, g = z[i] // 4, z[1 - i] // 4, z[3 - i]
        still = self.reader.still
        park = still >= 4 or (still and self.idle[q, g] >= 12) or self.reader.clash >= 2
        block = q if park and q not in (16, 52) else -1
        aisle = (13, 22, 31, 40)
        if self.junction >= 6 and q in aisle and p not in aisle and still < 6:
            block = 31 if g == 3 else q
        return block

    def choose_job(self, k, z, i, t, stock, block):
        s, h, q, pots, items = z[i], z[i + 2], z[1 - i] // 4, z[4], z[5]
        occupied = dict(items)
        count = min(6, max(1, t // 60 + 1))

        def rank(job):
            dt, child, cell, path = job
            value = dt + duration(
                k, *child, count - int(cell == 17), block, bool(self.reserve)
            )
            if cell not in SERVICE and child[0] // 4 == q:
                value += min(32, 5 + self.reader.still + 3 * self.reader.clash)
            if self.reader.clash and k.moves[s][path[0]] // 4 == q:
                value += 3
            if h == 1:
                if self.stocking and min(pots) <= 20 and cell == 61:
                    value += 80
                if self.stocking and cell == 9 and stock:
                    value += 10
            if h == 3 and cell == 6 and pots[1] > 20:
                if pots[0] > 21:
                    value += 9
                if self.far > 7:
                    value += 25
            return value, dt, cell

        for fallback in (False, True):
            if fallback:
                block = -1
                count = 1
            choices = [
                job
                for job in events(k, s, h, *pots, stock, block)
                if not (
                    h == 3
                    and (
                        job[2] in occupied or (stock or self.reserve) and job[2] in BITS
                    )
                )
            ]
            choices.extend(extra_jobs(k, s, h, *pots, stock, items))
            if not choices:
                continue
            while True:
                job = min(choices, key=rank)
                cost = rank(job)[0]
                if count == 1 or cost <= t:
                    break
                count -= 1
            if cost < 999 or fallback:
                return job[1][0], job[2]

    def relieve(self, k, z, i, cell):
        s, b, h = z[i], z[1 - i], z[i + 2]
        p, q = s // 4, b // 4
        jam = self.reader.clash

        if self.haven is not None:
            if self.haven == s:
                self.haven = self.site = None
            else:
                u = retreat(k, s, q, self.haven)
                if u is not None:
                    return u
        # After an extended wait, free the approach to a station. Each
        # waypoint includes facing and translation. Abandon a retreat as
        # soon as the other cook moves or if the route becomes blocked.
        if self.reader.hand >= 27 and self.reader.still >= 4 and not self.pulse:
            tours = ()
            if cell == 61 and q == 52:
                tours = (189, 82, 113, 124, 60)
            if cell == 9 and q == 10:
                tours = (82, 127, 201, 189)
            if (cell == 17 and q == 16) or (cell == 6 and q == 15):
                tours = (160, 124, 52, 209, 113)
            if tours:
                goal = tours[self.attempts[q] % len(tours)]
                self.attempts[q] += 1
                u = retreat(k, s, q, goal)
                if u is not None:
                    self.haven, self.site, self.pulse = goal, q, 19
                    return u
        if cell == 9 and h == 1 and q == 10 and self.reader.still >= 5 and z[5]:
            choices = [
                (len(path), x, path[0])
                for x, value in z[5]
                if x in WALL and value == 3
                for pose, path in journeys(k, s, q).get(x, ())
                if pose // 4 == x - 1
            ]
            if choices:
                self.pickup = True
                if jam == 1 and abs(q - p) in (2, 8, 10, 18):
                    return 4
                return min(choices)[2]
        if self.commands:
            u = self.commands[0]
            self.commands = self.commands[1:]
            return u
        if self.pause or (jam < 3 and self.drift[p, q] <= 5):
            return
        path = SIDESTEP.get((p, q))
        if not path or self.attempts[p, q] >= 3:
            return
        self.attempts[p, q] += 1
        self.pause = 4
        self.commands = path[1:]
        return path[0]

    def route(self, k, z, i, end, cell):
        s, b, h = z[i], z[1 - i], z[2 + i]
        p, q = s // 4, b // 4
        if cell in SERVICE and q == end // 4:
            return self.reader.service(k, z, i, cell)
        if (
            self.recent
            and q in (13, 22, 31, 40, 49)
            and p in (31, 40, 49)
            and q < p
            and face(b) == q + 9
        ):
            if p < 49:
                return 1
            return 3 if h == 1 and min(z[4]) > 20 else 2
        jam = self.reader.clash
        if jam >= 2 and abs(p - q) in (1, 9) and face(b) == p and q not in (10, 16, 52):
            if (p, q) in ((49, 48), (48, 47)):
                return 2
            if (p, q) in ((48, 49), (47, 48), (49, 40)):
                return 3
        for block in (q, -1) if jam or self.reader.still else (-1,):
            for pose, path in journeys(k, s, block).get(cell, ()):
                if pose == end:
                    if jam == 1 and abs(p - q) in (2, 8, 10, 18):
                        return 4
                    return path[0]

    def execute(self, k, z, i, end, cell):
        s, b, h, pots = z[i], z[1 - i], z[i + 2], z[4]
        p, q = s // 4, b // 4
        if p == end // 4:
            if s != end:
                return end % 4
            if h == 5 and cell in k.pots and pots[int(cell == 32)]:
                return 4
            return 5
        u = self.relieve(k, z, i, cell)
        if u is not None:
            return u
        u = self.route(k, z, i, end, cell)
        if (
            u is None
            or u == 5
            or (h == 5 and 0 < min(pots) < 20 and self.reader.hand < 17)
        ):
            return u
        if self.visits[s, b, u] < 3 and self.pairs[p, q, u] < 6:
            return u

        # Repeated attempts with the same poses get a higher cost. Explore a
        # different exit while retaining a bias toward the selected destination.
        def effort(a):
            v = k.moves[s][a]
            x = v // 4
            cost = (
                self.visits[s, b, a] + 0.5 * self.pairs[p, q, a] + 0.1 * self.local[x]
            )
            cost += 0.2 * (abs(x % 9 - end // 4 % 9) + abs(x // 9 - end // 36))
            cost += 0.16 * self.fail[p, q, a]
            if x == p:
                cost += 0.75
            if x == q:
                cost += 1.5 if self.reader.still >= 3 else 0.6
            if a == u:
                cost -= 0.2
            if v == s:
                cost += 0.2
            return cost, a

        return min(range(5), key=effort)

    def plan(self, k, z, i, t):
        q, h, g, pots, items = z[1 - i] // 4, z[i + 2], z[3 - i], z[4], z[5]
        if h == 5 and min(pots) > 20 or h == 3 and max(pots) <= 20:
            self.plans = None
            return clear_hand(k, z, i)
        stock = sum(BITS.get(c, 0) for c, v in items if v == 3)
        block = self.obstacle(z, i)
        if h != 1 or min(pots) > 20:
            self.stocking = 0
        if h == 1 and q == 52 and min(pots) <= 20 < max(pots):
            wait = self.reader.still + 1
            if wait >= (5 if g == 3 else 11) and (stock or wait >= 15):
                self.stocking = 22
        state = (
            h,
            tuple(v if v > 20 else 0 for v in pots),
            items,
            block,
            bool(self.stocking),
        )
        if self.plans and self.plans[0] != state:
            self.plans = None
        if self.reader.clash >= 3 or self.reader.hand % 18 == 17 or self.cycles[z] >= 4:
            self.plans = None
        if not self.plans:
            job = self.choose_job(k, z, i, t, stock, block)
            if not job:
                return
            self.plans = (state, *job)
        return self.execute(k, z, i, *self.plans[1:])


USEFUL = (12, 21, 30, 39, 14, 23, 41)


@lru_cache(1)
def book():
    with np.load(Path(__file__).with_name("banquet24.npz"), allow_pickle=False) as data:
        return {
            name[2:]: (data[name], data["i_" + name[2:]], data["a_" + name[2:]])
            for name in data.files
            if name.startswith("b_")
        }


def lookup(table, code):
    """The low three bits store the action. The high word indexes the row range."""
    if table is None:
        return
    buckets, offsets, moves = table
    prefix = code >> 29
    j = int(buckets.searchsorted(np.uint64(prefix)))
    if j == len(buckets) or int(buckets[j]) != prefix:
        return
    row = moves[int(offsets[j]) : int(offsets[j + 1])]
    value = (code & 0x1FFFFFFF) << 3
    idx = int(row.searchsorted(np.uint32(value)))
    if idx < len(row) and int(row[idx]) >> 3 == value >> 3:
        return int(row[idx]) & 7


def state_key(k, z, i, kind):
    """Remove only facings that cannot affect the next meaningful interaction."""
    s, b, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    if len(items) > 4 or (
        kind not in ("cool", "bring") and any(v == 9 for _, v in items)
    ):
        return
    normal, free, front = lane24.pose_map(k)
    cell = front[s]
    if cell in k.counters:
        present = any(x == cell for x, v in items)
        keep = cell in USEFUL and (h != 1 or g != 1)
        if h == 1:
            keep |= present
        elif not present and len(items) < 4:
            if h == 3:
                keep |= max(pots) <= 20
            elif h == 5:
                keep |= min(pots) > 20 or g == 5
    else:
        keep = (
            (h == 1 and cell in (9, 61))
            or (h == 9 and cell == 17)
            or (
                h in (3, 5)
                and cell in (6, 32)
                and (h == 5 or pots[int(cell == 32)] > 20)
            )
        )
    if not keep:
        s = free[s]
    if kind == "pose":
        b = normal[b]
    stock = 0
    for x, v in reversed(items):
        stock = (stock << 8) | x | (128 if v == 5 else 64 if v == 9 else 0)
    return (
        (stock << 30)
        | (s << 22)
        | (b << 14)
        | (min(3, h >> 1) << 12)
        | (min(3, g >> 1) << 10)
        | (pots[0] << 5)
        | pots[1]
    )


def style(e):
    """Evidence from compatible actions and two model-free movement priors."""
    s, r, w = e.sense24, e.track24, e.record24
    if r.t < 10:
        return 0, False
    err = min(s.loss) / r.t
    prob = s.prob[6]
    skills = flight24.profile(e, s, r)
    raw = skills[4] + skills[5]
    fit = max(r.fit.cum[3:]) / max(1, r.fit.n)
    features = w.stat.features()
    warm = features[0]
    scratch = skills[5] > 0.63 or (features[5] > 0.125 and skills[5] > 0.31)
    if (
        err > 0.19
        and raw > 0.80
        and (prob > 0.73 or fit < -1.10 or warm > fit - 0.23)
        or err > 0.45
        and fit < -1.0
    ):
        return 2, scratch
    if err > 0.16 and raw > 0.60 and (prob > 0.50 or fit < -0.95 or warm > fit - 0.18):
        return 1, scratch
    return 0, scratch


def response(e):
    r, s, est = e.room_r24, e.sense24, e.room_like24
    n = est.n
    if n < 5 or r.stall >= 5 or r.repeat >= 5 or r.freeze >= 24:
        return
    pose, distance, direct = est.cum[3:]
    top = max(pose, distance, direct)
    rule = max(est.cum[:3])
    x, y, z = s.lp
    errors = min(s.loss)
    if errors <= max(1, 0.095 * s.n) and rule >= top - 2.35:
        if y >= max(x, z) + 1.25 and s.n > 5:
            return "bring"
        return "cool"
    if errors < 2:
        return
    if n >= 6 and direct > max(pose, distance, rule + 1.2) and top / n > -0.99:
        return "direct"
    if top < rule + 1.4 or top / n < -1.15:
        return
    if n < 15 and (top / n < -0.96 or r.error() > 0.52):
        return
    if n > 16 and top / n < -0.78 and s.prob[6] > 0.83:
        return
    if n > 15 and r.error() > 0.47:
        return
    if distance + min(1.7, 23 / n) >= max(direct, pose):
        return "distance"
    return "direct" if direct > pose else "pose"


def choose(e, obs, prior):
    """Keep the original traffic handler's observation state up to date first."""
    if not hasattr(e, "room_r24") or e.track24.t < 16 or style(e)[0]:
        return prior
    kind = response(e)
    if kind is None:
        return prior
    code = state_key(e.k, e.sense24.previous, e.role, kind)
    if code is None:
        return prior
    policies = book()
    move = None
    remaining = obs["remaining"]
    if code < (1 << 56) and 0 < remaining <= 126:
        move = lookup(policies.get(kind + "_finish"), code | (remaining << 56))
    if move is None:
        move = lookup(policies[kind], code)
    if move is None:
        return prior
    e.response.reset_motion()
    e.exchange.clear()
    e.room_r24.last = move
    return move


def action(e, obs, gate, prior):
    """Respect the established contingency branch and its fallback decision."""
    if not hasattr(e, "tureen24"):
        e.tureen24 = Guard()
    plan = e.tureen24
    sense = e.sense24
    plan.watch(e.k, sense.previous, e.role, sense.last)
    strength, scratch = style(e)
    active = e.track24.t >= 16 and strength >= 2 and not scratch
    plan.trust = 26 if active else max(0, plan.trust - 1)
    if plan.trust and not scratch:
        active = True
    if active and not gate:
        proposed = plan.plan(e.k, sense.previous, e.role, obs["remaining"])
        if proposed is not None:
            return proposed
    else:
        plan.plans = None
    return prior
