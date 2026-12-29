"""One-slot solo dispatch with a moving obstruction, both stoves and local traffic history."""
from collections import Counter
from functools import lru_cache

from brigade24 import Run, BITS, SERVICE, WALL, face, events
from robust import journeys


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
    s, q = z[i], z[1-i] // 4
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
    (46, 47): (0, 2, 1), (47, 48): (0, 1), (48, 49): (3, 0, 1),
    (49, 48): (0, 1), (50, 49): (2, 0, 1), (49, 40): (2, 3),
}


@lru_cache(1536)
def retreat(k, s, block, goal):
    if goal == s:
        return 4
    queue = [(s, None)]
    seen = {s}
    for pose, first in queue:
        for action, child in enumerate(k.moves[pose][:4]):
            if child//4 == block or child in seen:
                continue
            u = action if first is None else first
            if child == goal:
                return u
            seen.add(child)
            queue.append((child, u))


class Guard:
    def __init__(self):
        self.reader = Run()
        self.plans = None
        self.idle = Counter()
        self.cycles = Counter()
        self.visits = Counter()
        self.pairs = Counter()
        self.local = Counter()
        self.fail = Counter()
        self.junction = self.recent = self.stocking = self.far = 0
        self.loads = 0
        self.reserve = self.pause = self.pulse = 0
        self.pickup = self.site = self.haven = None
        self.attempts = Counter()
        self.drift = Counter()
        self.commands = ()
        self.age = 0

    def watch(self, k, z, i, last):
        old = self.reader.old
        self.reader.watch(k, z, i, last)
        if old is None:
            return
        j = 1-i
        s, b, h, g = z[i], z[j], z[i+2], z[j+2]
        self.age += 1
        self.reserve = max(0, self.reserve - 1)
        self.pause = max(0, self.pause - 1)
        self.pulse = max(0, self.pulse - 1)
        if not self.pulse or b//4 != self.site:
            self.haven = self.site = None
        p, q = s // 4, b // 4
        a, r = old[i], old[j]
        if old[i+2] != h:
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
            self.visits[a,r,last] += 1
            self.pairs[a//4,r//4,last] += 1
            if self.reader.clash:
                self.fail[a//4,r//4,last] += 1
        self.local[p] += 1
        self.drift[p,q] += 1
        if old[2:] != z[2:]:
            self.cycles.clear()
        self.cycles[z] += 1
        if b == r and g == old[j+2] and not self.reader.clash:
            self.idle[q,g] += 1
        elif r//4 == q and (g != old[j+2] or k.moves[r][b%4]//4 == q):
            self.idle[q,old[j+2]] += 1
        if old[j+2] == 3 and g != 3 and face(r) in k.pots:
            self.loads += 1
        if q in (13,22,31,40,49):
            self.junction = min(32, self.junction + 2)
        else:
            self.junction = max(0, self.junction - 1)
        self.far = self.far + 1 if q == 15 else max(0, self.far - 1)
        self.recent = 7 if self.reader.clash >= 2 else max(0, self.recent - 1)
        self.stocking = max(0, self.stocking - 1)

    def obstacle(self, z, i):
        p, q, g = z[i]//4, z[1-i]//4, z[3-i]
        still = self.reader.still
        park = still >= 4 or (still and self.idle[q,g] >= 12) or self.reader.clash >= 2
        block = q if park and q not in (16,52) else -1
        aisle = (13,22,31,40)
        if self.junction >= 6 and q in aisle and p not in aisle and still < 6:
            block = 31 if g == 3 else q
        return block

    def choose_job(self, k, z, i, t, stock, block, mode):
        s, h, q, pots, items = z[i], z[i+2], z[1-i]//4, z[4], z[5]
        occupied = dict(items)
        count = min(6, max(1, t//60 + 1))

        def rank(job):
            dt, child, cell, path = job
            value = dt + duration(k, *child, count - int(cell == 17), block, bool(self.reserve))
            if cell not in SERVICE and child[0]//4 == q:
                value += min(32, 5 + self.reader.still + 3*self.reader.clash)
            if self.reader.clash and k.moves[s][path[0]]//4 == q:
                value += 3
            if h == 1:
                if mode in (8,32) and min(pots) <= 20 and cell != 61:
                    value += 5
                if self.stocking and min(pots) <= 20 and cell == 61:
                    value += 80
                if self.stocking and cell == 9 and stock:
                    value += 10
            if h == 3 and cell == 6 and pots[1] > 20:
                if mode in (24,32) and pots[0] > 21:
                    value += 9
                if self.far > 7:
                    value += 25
            return value, dt, cell

        for fallback in (False, True):
            if fallback:
                block = -1
                count = 1
            choices = [
                job for job in events(k, s, h, *pots, stock, block)
                if not (h == 3 and (job[2] in occupied or (stock or self.reserve) and job[2] in BITS))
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
        s, b, h, g = z[i], z[1-i], z[i+2], z[3-i]
        p, q = s//4, b//4
        v = self.variant
        jam = self.reader.clash

        if self.haven is not None:
            if self.haven == s:
                self.haven = self.site = None
            else:
                u = retreat(k,s,q,self.haven)
                if u is not None:
                    return u
        minimum = (999, 18, 27, 36, 48)[v%5]
        if self.reader.hand >= minimum and self.reader.still >= 4 and not self.pulse and v%5:
            tours = ()
            if cell == 61 and q == 52:
                tours = (189, 82, 113, 124, 60)
                if v//5 == 1:
                    tours = (113, 82, 189, 124, 60)
                if v//5 == 2:
                    tours = (82, 124, 113, 189, 60)
                if v//5 == 3:
                    tours = (124, 113, 82, 189, 60)
            if cell == 9 and q == 10:
                tours = (82, 127, 201, 189)
            if v < 10 and ((cell == 17 and q == 16) or (cell == 6 and q == 15)):
                tours = (160, 124, 52, 209, 113)
            if tours:
                goal = tours[self.attempts[q] % len(tours)]
                self.attempts[q] += 1
                u = retreat(k,s,q,goal)
                if u is not None:
                    self.haven, self.site, self.pulse = goal, q, 19
                    return u
        if cell == 9 and h == 1 and q == 10 and self.reader.still >= 5 and z[5]:
            choices = [
                (len(path), x, path[0]) for x,vv in z[5] if x in WALL and vv == 3
                for pose,path in journeys(k,s,q).get(x,()) if pose//4 == x-1
            ]
            if choices:
                self.pickup = True
                if v%5 and jam == 1 and abs(q-p) in (2,8,10,18):
                    return 4
                return min(choices)[2]
        if self.commands:
            u = self.commands[0]
            self.commands = self.commands[1:]
            return u
        if self.pause or (jam < 3 and self.drift[p,q] <= 5):
            return
        path = SIDESTEP.get((p,q))
        if not path or self.attempts[p,q] >= 3:
            return
        self.attempts[p,q] += 1
        self.pause = 4
        self.commands = path[1:]
        return path[0]

    def route(self, k, z, i, end, cell):
        s, b, h = z[i], z[1-i], z[2+i]
        p, q = s//4, b//4
        if cell in SERVICE and q == end//4:
            return self.reader.service(k,z,i,cell)
        if self.recent and q in (13,22,31,40,49) and p in (31,40,49) and q < p and face(b) == q + 9:
            if p < 49:
                return 1
            return 3 if h == 1 and min(z[4]) > 20 else 2
        jam = self.reader.clash
        if jam >= 2 and abs(p-q) in (1,9) and face(b) == p and q not in (10,16,52):
            if (p,q) in ((49,48),(48,47)):
                return 2
            if (p,q) in ((48,49),(47,48),(49,40)):
                return 3
        for block in (q,-1) if jam or self.reader.still else (-1,):
            for pose, path in journeys(k,s,block).get(cell,()):
                if pose == end:
                    if jam == 1 and abs(p-q) in (2,8,10,18):
                        return 4
                    return path[0]

    def execute(self, k, z, i, end, cell):
        s, b, h, pots = z[i], z[1-i], z[i+2], z[4]
        p, q = s//4, b//4
        if p == end//4:
            if s != end:
                return end%4
            if h == 5 and cell in k.pots and pots[int(cell == 32)]:
                return 4
            return 5
        u = self.relieve(k,z,i,cell)
        if u is not None:
            return u
        u = self.route(k,z,i,end,cell)
        if u is None or u == 5 or (h == 5 and 0 < min(pots) < 20 and self.reader.hand < 17):
            return u
        if self.visits[s,b,u] < 3 and self.pairs[p,q,u] < 6:
            return u

        # Repeated attempts with the same poses get a higher cost. Explore a
        # different exit while retaining a bias toward the selected destination.
        def effort(a):
            v = k.moves[s][a]
            x = v//4
            cost = self.visits[s,b,a] + .5*self.pairs[p,q,a] + .1*self.local[x]
            cost += .2*(abs(x%9-end//4%9) + abs(x//9-end//36))
            cost += .16*self.fail[p,q,a]
            if x == p:
                cost += .75
            if x == q:
                cost += 1.5 if self.reader.still >= 3 else .6
            if a == u:
                cost -= .2
            if v == s:
                cost += .2
            return cost, a

        return min(range(5), key=effort)

    def plan(self, k, z, i, t, mode):
        self.variant = mode%20
        mode = (24, 48, 32, 8)[mode//20%4]
        q, h, g, pots, items = z[1-i]//4, z[i+2], z[3-i], z[4], z[5]
        if h == 5 and min(pots) > 20 or h == 3 and max(pots) <= 20:
            self.plans = None
            return clear_hand(k,z,i)
        stock = sum(BITS.get(c,0) for c,v in items if v == 3)
        block = self.obstacle(z,i)
        if h != 1 or min(pots) > 20:
            self.stocking = 0
        if h == 1 and q == 52 and min(pots) <= 20 < max(pots):
            wait = self.reader.still + 1
            if wait >= (5 if g == 3 else 11) and (stock or wait >= 15):
                self.stocking = 22
        state = (h, tuple(v if v > 20 else 0 for v in pots), items, block, bool(self.stocking))
        if self.plans and self.plans[0] != state:
            self.plans = None
        if self.reader.clash >= 3 or self.reader.hand%18 == 17 or self.cycles[z] >= 4:
            self.plans = None
        if not self.plans:
            job = self.choose_job(k,z,i,t,stock,block,mode)
            if not job:
                return
            self.plans = (state, *job)
        return self.execute(k,z,i,*self.plans[1:])

