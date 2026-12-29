"""Take a static-kitchen delivery route when a teammate has held the same station for a long time."""

from dynamics import encode
from work13 import area, enact
from robust import alone
import aisle25, rapid25, carriage25

MODE = 0


class History:
    def __init__(self):
        self.z = None
        self.a = 4
        self.still = self.held = self.idle = self.wait = self.n = 0
        self.path = []
        self.tiles = []

    def observe(self, k, z, i):
        old = self.z
        self.z = z
        if old is None:
            return
        y = z[1 - i] // 4
        self.n += 1
        self.wait = max(0, self.wait - 1)
        self.still = self.still + 1 if y == old[1 - i] // 4 else 0
        self.held = self.held + 1 if z[3 - i] == old[3 - i] else 0
        self.idle = self.idle + 1 if z[2 + i] == old[2 + i] else 0
        if not self.held:
            self.tiles.clear()
        self.tiles.append(y)
        if len(self.tiles) > 42:
            self.tiles.pop(0)
        if not self.still or not self.held or k.moves[old[i]][self.a] != z[i]:
            self.path.clear()
            self.wait = 0


def attempt(k, z, i, r, left):
    if area(k) < 0:
        return
    r.observe(k, z, i)
    if r.path:
        return r.path.pop()
    if r.wait or left < 9:
        return
    s, q, h, v, timers, it = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], z[5]
    y = q // 4
    ready = min(r.still, r.held) >= (27, 18, 25, 42, 22)[MODE]
    if MODE == 1 and min(timers) <= 20 and v == 5 and min(timers) > 0:
        return
    if MODE in (2, 4) and r.still >= 7 and r.held >= 30 and r.tiles.count(y) >= 24:
        ready = True
    if not ready:
        return
    horizon = min(left, (129, 82, 124, 160, 144)[MODE])
    path = alone(k, y, (s, h, timers, it), horizon)
    if not path:
        r.wait = 9
        return
    take = (25, 17, 21, 49, 40)[MODE]
    r.path = list(reversed(path[:take]))
    return r.path.pop()


def choose(e, obs, old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e, "silent25"):
        e.silent25 = History()
    r = e.silent25
    a = attempt(e.k, encode(e.k, obs), e.role, r, obs["remaining"])
    if a is None:
        r.a = aisle25.choose(e, obs, old)
    else:
        e.used24 = getattr(e, "used24", 0) + 1
        r.a = enact(e, a)
    return r.a
