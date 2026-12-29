"""Three-step forecasts of crossings on both approaches to the central stove."""

import numpy as np
from port26 import Port
from option25 import paths, FAR
from functools import lru_cache


@lru_cache(4096)
def project(k, s, c):
    out = [s]
    for _ in range(3):
        s = k.moves[s][paths(k, s)[c].first]
        out.append(s)
    return out


class Forecast(Port):
    def pick_task(self, z, t, p):
        self.projected = len(p[0]) > 368
        return super().pick_task(z, t, p)

    def features(self, z, t):
        x, h = super().features(z, t)
        if not getattr(self, "projected", True):
            return x, h
        k = self.k
        i = self.i
        s = z[i]
        q = z[1 - i]
        hand = z[2 + i]
        mate = z[3 - i]
        busy = min(z[4]) <= 20
        need = max(z[4]) > 20
        l = min(z[4])
        p = paths(k, s)
        r = paths(k, q)
        dest = -1
        price = 100

        def offer(c, bias):
            nonlocal price, dest
            cost = 2 * r.get(c, FAR).d + bias
            if cost < price:
                price, dest = cost, c

        if mate == 9:
            offer(17, 0)
        if mate in (3, 5):
            for c, a in zip(k.pots, z[4]):
                if mate == 3 and a > 20:
                    offer(c, a - 21)
                if mate == 5 and a <= 20:
                    offer(c, a // 2)
        if mate == 1:
            if need:
                offer(9, 0)
            if busy and hand != 5:
                offer(61, l // 2 - 6)
            for c, v in z[5]:
                if v == 9:
                    offer(c, -35)
                if v == 3 and need:
                    offer(c, -3)
                if v == 5 and busy and hand != 5:
                    offer(c, l // 2 - 7)
        if dest < 0:
            future = [q]
            for _ in range(3):
                future.append(k.moves[future[-1]][q % 4])
        else:
            future = project(k, q, dest)
        f = []
        for c in self.target:
            if c not in p:
                f.extend((0, 0, 0, 0))
                continue
            own = project(k, s, c)
            cross = front = through = False
            for j in (1, 2, 3):
                u = own[j] // 4
                cross |= u == future[j] // 4
                front |= u == future[j - 1] // 4 and own[j - 1] // 4 == future[j] // 4
                through |= u == q // 4
            f.extend((cross, front, through, c == dest))
        f.extend(c == dest for c in (9, 61, 6, 32, 17, 12, 21, 30, 39, 14))
        a = self.total[1]
        f.extend(
            (
                self.hold[1] > 35,
                self.hold[1] > 70,
                a[5] > 1,
                a[3] > 1,
                a[0] > a[2] + 2,
                a[1] > a[3] + 2,
                a[2] > 2 * a[4] + 3,
                47 <= q // 4 <= 51 and self.still[1] >= 4,
                47 <= s // 4 <= 51 and self.still[0] >= 4,
            )
        )
        f.extend(u // 4 == s // 4 for u in future[1:])
        for v in k.moves[s][:4]:
            f.extend((v // 4 == future[1] // 4, v // 4 == future[2] // 4))
        return np.concatenate((x, np.asarray(f + [0.0] * (80 - len(f)), "f"))), h
