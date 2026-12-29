"""Public multiroom. Coordinate the two cooks using the order of shelf transfers."""

import numpy as np
from option25 import paths, closest, FAR
from atrium25 import Canto, degree
from sprout25 import load, logits
from dynamics import encode


class Port(Canto):
    strong = True
    policy = None
    prior_move = 4

    def move(self, z, t):
        if self.pick == 1 and self.intent[1] != dict(z[5]).get(14, 0):
            return -1
        if 0 <= self.pick < 12 and self.jam and self.still[1] <= 3:
            k = self.k
            i = self.i
            s = z[i]
            q = z[i ^ 1] // 4
            c = self.target[self.pick]
            r = paths(k, s).get(c, FAR)
            if r.first < 4 and k.moves[s][r.first] // 4 == q and c not in paths(k, s, q):
                return r.first
        return super().move(z, t)

    def pick_task(self, z, t, p):
        u = self.move(z, t) if self.pick >= 0 else -1
        if u >= 0:
            return u
        x, h = self.features(z, t)
        y = logits(x, h, p)
        a = int(y.argmax())
        if (
            (self.tail >= 3 and self.tail % 4 == 3)
            or (self.empty >= 28 and self.empty % 5 == 3)
            or (self.blocked >= 7 and t % 5 == 0)
        ):
            y[a] -= 100
            alt = int(y.argmax())
            if h[alt] > -40:
                a = alt
        self.pick = a
        self.tick = t
        u = self.move(z, t)
        return u if u >= 0 else 4

    def menu(self, z):
        k = self.k
        i = self.i
        s = z[i]
        h = z[i + 2]
        p = paths(k, s)
        need = max(z[4]) > 20
        l = min(z[4])
        stock = dict(z[5])
        target = [-1] * 12
        intent = [0] * 12
        for n, c in enumerate(k.onions[:2]):
            if c in p:
                target[n] = c
                intent[n] = 3
        for n, group in ((2, k.plates), (5, k.goals)):
            target[n] = min((c for c in group if c in p), key=lambda c: p[c].d, default=-1)
            intent[n] = 5 if n == 2 else 9
        for n, c in enumerate(k.pots):
            target[3 + n] = c
            intent[3 + n] = 3 if z[4][n] > 20 else 5
        for n, c in enumerate((12, 21, 30, 39)):
            if c in p:
                target[n + 6] = c
                intent[n + 6] = stock.get(c, 0)
        target[1] = 14
        intent[1] = stock.get(14, 0)
        d = v = 90
        for c in sorted(k.counters):
            if c not in p:
                continue
            item = stock.get(c)
            if not item:
                cost = 3 * p[c].d + min(15, closest(k, p[c].end)[int(h == 3)])
                if cost < d:
                    d = cost
                    target[10] = c
            else:
                cost = p[c].d + (
                    -20
                    if item == 9
                    else 8 * int(not need)
                    if item == 3
                    else (-5 if l <= 8 else 1)
                    if l <= 20
                    else 8
                )
                if cost < v:
                    v = cost
                    target[11] = c
                    intent[11] = item
        self.target = target
        self.intent = intent

    def features(self, z, t):
        self.menu(z)
        k = self.k
        i = self.i
        j = 1 - i
        hand = z[i + 2]
        mate = z[j + 2]
        q = z[j]
        s = z[i]
        l = min(z[4])
        need = sum(max(0, v - 20) for v in z[4])
        busy = sum(v <= 20 for v in z[4])
        stock = [v for c, v in z[5]]
        load = stock.count(3)
        plates = stock.count(5)
        f = [
            t / 400.0,
            t > 340,
            t > 367,
            t > 385,
            min(1.0, (400 - t) * 0.022),
            need / 6.0,
            busy * 0.5,
            need == 0,
            need == 1,
            load / 3.0,
            plates * 0.5,
            l <= 20,
            l <= 10,
            l <= 3,
        ]
        p = paths(k, s)
        r = paths(k, q)
        for b in (0, 1):
            u = z[i ^ b]
            v = u // 4
            f.extend(v % k.w == c for c in range(1, 8))
            f.extend(v // k.w == c for c in range(1, 8))
            f.extend(u % 4 == a for a in range(4))
            f.extend(z[(i ^ b) + 2] == a for a in (1, 3, 5, 9))
            f.extend(min(16, x) * 0.07 for x in closest(k, u))
            f.extend(
                (
                    degree(k, v) / 4.0,
                    min(1.0, self.hold[b] / 23.0),
                    self.hold[b] >= 10,
                    self.hold[b] >= 22,
                    min(1.0, self.still[b] / 13.0),
                    self.still[b] >= 3,
                    self.still[b] >= 8,
                )
            )
            for a in range(7):
                f.extend(
                    (
                        min(1.6, self.total[b][a] * (1.4 if a == 6 else 14.0) / (t + 16.0)),
                        min(1.8, self.trend[b][a] * (0.057 if a == 6 else 0.6)),
                        self.total[b][a] != 0,
                    )
                )
            for a in (0, 1):
                f.extend(
                    (
                        self.got[b][a] > 0,
                        self.sent[b][a] > 0,
                        min(1.0, self.got[b][a] * 27.0 / (t + 11.0)),
                        min(1.0, self.sent[b][a] * 27.0 / (t + 11.0)),
                    )
                )
            f.append(min(1.0, self.contacts[b] * 8.0 / (t + 10.0)))
        for v in (0, 1):
            if v >= len(z[4]):
                f.extend([0.0] * 18)
                continue
            a = z[4][v]
            c = k.pots[v]
            u = p.get(c, FAR)
            g = r.get(c, FAR)
            f.extend(
                (
                    a == 0,
                    a == 21,
                    a == 22,
                    a == 23,
                    a <= 20,
                    min(20, a) / 20.0,
                    a <= 6,
                    a <= 13,
                    a <= 2,
                    max(a - 20, 0) / 3.0,
                    a <= 20 and u.d + 2 >= a,
                    a <= 20 and g.d + 2 >= a,
                    u.d <= g.d,
                    g.d <= 2,
                )
            )
            for b in (0, 1):
                for rj in (0, 1):
                    f.append(min(1.4, self.onpot[b][v][rj] * 32.0 / (t + 18.0)))
        f.extend(
            (
                self.jam / 6.0,
                min(1.0, self.blocked * 0.33),
                self.blocked >= 1,
                min(1.0, self.tail / 9.0),
                min(1.0, self.failure / 14.0),
                min(1.0, self.empty / 30.0),
                self.empty > 24,
                self.empty > 46,
                (s // 4 % k.w - q // 4 % k.w) / 7.0,
                (s // 4 // k.w - q // 4 // k.w) / 7.0,
            )
        )
        f.extend(self.last == a for a in range(6))
        h = [-80.0] * 18
        good = 0
        near = any(u // 4 == q // 4 for u in k.moves[s][:4])
        for a, (c, u) in enumerate(zip(self.target, self.intent)):
            if c < 0 or c not in p:
                f.extend([0.0] * 10)
                continue
            d = p[c].d
            act = p[c].first
            hit = k.moves[s][act] // 4 == q // 4
            x = -80.0
            col = s // 4 % 9
            left = col <= 2
            want = max(z[4][1] - 20, 0)
            if a == 0 and hand == 1:
                x = 3.55 - 0.21 * d - 1.45 * (not need) - 1.2 * (need == 1 and mate == 3)
            if a == 1 and not u and hand == 3 and col == 4:
                x = 1.1 - 0.2 * d + 0.95 * (mate == 1 and q // 4 % 9 >= 6)
            if a == 2 and hand == 1:
                x = (
                    ((4.35 if l <= 12 else 3.1) if l <= 20 else -1.15)
                    - 0.23 * d
                    - 1.6 * (mate == 5)
                )
            if a in (3, 4) and hand == u:
                v = z[4][a - 3]
                x = 5.0 - (v - 21) * 0.55 - 0.21 * d if u == 3 else 6.2 - max(v, d) * 0.25
                if a == 4 and u == 3:
                    x += 0.84
            if a == 5 and hand == 9:
                x = 7.0
            if 6 <= a <= 9:
                if hand == 3 and left and not u and load < 3:
                    x = (
                        3.35
                        - 0.29 * d
                        + 0.72 * (want > load + 1)
                        + 0.4 * (a in (6, 8))
                        - 0.6 * load
                    )
                if hand == 1 and u == 3 and not left and need:
                    x = 4.45 - 0.27 * d + 0.87 * (want > 0)
                if hand == 1 and u == 5 and busy:
                    x = 3.8 - 0.31 * d
                if hand == 1 and u == 9:
                    x = 6.8 - 0.28 * d
            if a == 10 and hand in (3, 5):
                x = (
                    (-3.5 if need else -0.2) if hand == 3 else (-3.3 if busy else 2.0)
                ) - 0.4 * d
            if a == 11 and hand == 1 and u and (not left or u != 3 or c % 9 != 3):
                x = (
                    7.5
                    if u == 9
                    else (4.3 if busy and mate != 5 else -2.0)
                    if u == 5
                    else 3.6
                    if need
                    else -2.2
                ) - 0.31 * d
            if x > -20.0 and hit:
                x -= 0.8
            h[a] = x
            good += x > -1.0
            f.extend(
                (
                    1,
                    u == 3,
                    u == 5,
                    u == 9,
                    min(16, d) * 0.067,
                    min(16, r.get(c, FAR).d) * 0.067,
                    hit,
                    act == 5,
                    k.moves[s][act] // 4 == k.moves[q][q % 4] // 4,
                    x > -20.0,
                )
            )
        fight = near or self.blocked or self.jam or self.empty > 27
        h[12] = (-1.0 if self.blocked else -3.3) if fight else -80.0
        h[13] = -3.0 if good else -0.86
        for a, v in enumerate(k.moves[s][:4]):
            c = v // 4
            f.extend(
                (c == q // 4, c == s // 4, c == k.moves[q][q % 4] // 4, degree(k, c) / 4.0)
            )
            if c != s // 4 and c != q // 4:
                h[14 + a] = (
                    (-1.2 if self.blocked else -3.1) if fight else (-5.8 if good else -2.7)
                )
        for b in (0, 1):
            cell = z[b ^ i] // 4
            xx = cell % 9
            f.extend(cell == c for c in (10, 11, 19, 31, 33, 52, 16, 49))
            f.extend(
                (
                    xx <= 2,
                    xx >= 6,
                    cell >= 46,
                    xx == 4,
                    self.total[b][2] > 0,
                    self.total[b][4] > 0,
                    self.total[b][4] > 1,
                    self.total[b][5] > 0.9,
                )
            )
        f.extend([0.0] * (368 - len(f)))
        return np.asarray(f, "f"), np.asarray(h, "f")
