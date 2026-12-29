"""Observable movement and station events used for choosing a complementary role."""

from functools import lru_cache
from collections import Counter
import numpy as np
from track25 import Track
from roomsignals25 import Signals
from cross import intend

TICKS = (12, 16, 20, 24, 30, 38, 48, 60, 76, 96, 126)


class Compass:
    def __init__(self):
        self.log = Track()
        self.sig = Signals()
        self.prev = None
        self.old = None
        self.past = None
        self.east = self.west = self.moving = self.same = self.flips = self.push = (
            self.maxrun
        ) = self.run = 0
        self.turn = [0] * 8
        self.sample = Counter()

    def observe(self, k, z, i, a, t):
        w = self.log
        w.last = a
        x = w.old
        w.observe(k, z, i, t)
        self.sig.watch(k, z, i, a)
        if x is None:
            return
        j = 1 - i
        before = x[j]
        after = z[j]
        hand = x[2 + j]
        claw = z[2 + j]
        c = before // 4
        d = after // 4
        if c != d:
            self.run += 1
            self.maxrun = max(self.run, self.maxrun)
            self.turn[after % 4] += 1
            self.flips += after % 4 == (before % 4 ^ 1)
        else:
            self.run = 0
            if before != after:
                self.turn[4] += 1
            elif hand == claw:
                self.turn[5] += 1
        if c == d and claw == hand:
            self.turn[6] += 1
        if claw != hand:
            self.turn[7] += 1
        if self.prev == after:
            self.same += 1
        if self.old == after:
            self.push += 1
        self.old = self.prev
        self.prev = before
        self.sample[(before, hand)] += 1
        if claw == 3 and hand != 3 and c == 10:
            self.west += 1
        if claw == 5 and hand != 5 and c == 52:
            self.east += 1
        if hand == 3 and c != d:
            self.moving += 1

    def features(self, z, i, t):
        w = self.log
        s = self.sig
        n = max(1, t)
        f = [
            t / 100,
            min(1.0, 24 / n),
            min(w.bad) / n,
            max(w.ll) / n,
            w.moved / n,
            w.jams / n,
            w.nochange / n,
            w.dry / n,
            w.silent / n,
            w.fetched > 0,
            w.fed > 0,
            w.sold > 0,
            w.ready > 0,
            w.plated > 0,
            self.west > 0,
            self.east > 0,
            self.moving / n,
            self.maxrun / n,
            self.flips / n,
            self.same / n,
            self.push / n,
            len(self.sample) / n,
            max(self.sample.values(), default=0) / n,
        ]
        f.extend(
            x / n
            for x in [
                *w.stats[1],
                *self.turn,
                s.peak,
                s.maximum,
                len(s.positions),
                len(s.poses),
                len(s.pairs),
                max(s.positions.values(), default=0),
                max(s.poses.values(), default=0),
                max(s.pairs.values(), default=0),
                *s.v,
                *s.time,
                *s.stops,
                *s.prog,
                *s.closer,
            ]
        )
        return f


@lru_cache(2)
def get(path):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[k] for k in "msAaBbCc")


def proba(w, x):
    m, s, A, a, B, b, C, c = w
    v = np.clip((np.asarray(x, "f") - m) * s, -4.0, 4.0)
    h = np.tanh((v[:, None, :] @ A)[:, 0] + a)
    z = np.tanh((h[:, None, :] @ B)[:, 0] + b)
    o = (z[:, None, :] @ C)[:, 0] + c
    y = np.exp(o - o.max(1, keepdims=True))
    return (y / y.sum(1, keepdims=True)).mean(0)
