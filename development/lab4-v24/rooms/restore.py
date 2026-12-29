"""One-slot solo dispatch with a moving obstruction, both stoves and local traffic history."""
from collections import Counter
from functools import lru_cache

from brigade24 import Run, BITS, SERVICE, WALL, face, events
from robust import journeys


@lru_cache(68000)
def duration(k, s, h, upper, center, stock, orders, block):
    """Minimum remaining time under a fixed blockage and at most one open shelf."""
    if orders <= 0:
        return 0
    if block in (16, 52) or (block == 10 and orders > 1):
        return 999
    shortest = 999
    for steps, future, target, _ in events(k, s, h, upper, center, stock, block):
        if h == 3 and stock and target in BITS:
            continue
        eta = steps + duration(k, *future, orders - int(target == 17), block)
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

    def watch(self, k, z, i, last):
        old = self.reader.old
        self.reader.watch(k, z, i, last)
        if old is None:
            return
        j = 1-i
        s, b, h, g = z[i], z[j], z[i+2], z[j+2]
        p, q = s // 4, b // 4
        a, r = old[i], old[j]
        if old[i+2] != h:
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
            value = dt + duration(k, *child, count - int(cell == 17), block)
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
                if not (h == 3 and (job[2] in occupied or stock and job[2] in BITS))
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

