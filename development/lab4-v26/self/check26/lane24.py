"""Public two-stove corridor response module.

An offline sparse MDP solves the sequencing problem with different navigation
priors. The fallback is the complete frozen V22-S policy. No teammate identity
or seed is available to the dispatcher.
"""

from dynamics import encode
from likelihood24 import Est
from robust import journeys
from detect20 import compass, evidence
from belief20 import Belief
from functools import lru_cache
import numpy as np


@lru_cache(2)
def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            k[2:]: (data[k], data["a_" + k[2:]])
            for k in data.files
            if k.startswith("k_")
        }


@lru_cache(2)
def pose_map(k):
    # All directions pointing to open floor on a tile have the same cost
    # for initiating a new move. Keep facings at relevant interactive sites.
    normal = compass(k)
    free = {
        s: 4 * (s // 4) + next(a for a, v in enumerate(n[:4]) if v // 4 != s // 4)
        for s, n in k.moves.items()
    }
    offsets = (-k.w, k.w, 1, -1)
    front = {s: s // 4 + offsets[s % 4] for s in k.moves}
    return normal, free, front


def key(k, z, i, simplify_other):
    if len(z[5]) > 3:
        return
    s, q, h, g = z[i], z[1 - i], z[2 + i], z[3 - i]
    normal, free, front = pose_map(k)
    c = front[s]
    if c in k.floor:
        s = normal[s]
    elif c in k.counters:
        # Interior shelves can be reached from two different rooms.
        useful = c in (12, 21, 30, 39, 14, 23, 41)
        if not (
            (h == 1 and any(t == c for t, v in z[5]))
            or ((h == 3 or g != 1) and useful)
            or (h == 5 and min(z[4]) > 20)
        ):
            s = free[s]
    elif not (
        (h == 1 and (c in k.onions or c in k.plates))
        or (h == 9 and c in k.goals)
        or (h in (3, 5) and c in k.pots)
    ):
        s = free[s]
    if simplify_other:
        q = normal[q]
    pack = 0
    for t, v in reversed(z[5]):
        if v == 9:
            return
        pack = 256 * pack + t + 128 * (v == 5)
    return (
        (pack << 34)
        | (s << 25)
        | (q << 16)
        | ((h >> 1) << 13)
        | ((g >> 1) << 10)
        | (z[4][0] << 5)
        | z[4][1]
    )


def lookup(book, value):
    if value is None or book is None:
        return
    states, moves = book
    j = int(states.searchsorted(np.uint64(value)))
    if j < len(states) and int(states[j]) == value:
        return int(moves[j])


WALL = (12, 21, 30, 39)


class Supply:
    """Batch ingredients through the divider when the other cook leaves the lane."""

    def __init__(self):
        self.touch = 0
        self.last = None
        self.cool = 0
        self.focus = False
        self.inv = None
        self.room = 0.0
        self.lastpos = None
        self.lock = 0
        self.supply = 0

    def update(self, k, z, i):
        s, b, h, g = z[i], z[1 - i], z[2 + i], z[3 - i]
        self.touch = (self.touch + 1) if h == self.inv else 0
        self.inv = h
        self.room = 0.95 * self.room + (b // 4 % 9 == 4)
        self.lock = self.lock + 1 if b // 4 == self.lastpos else 0
        self.lastpos = b // 4
        self.supply += int(
            self.last is not None
            and self.last[2 + i] == 3
            and h == 1
            and self.last[5] != z[5]
        )
        self.last = z
        self.cool = max(0, self.cool - 1)

    def act(self, k, z, i, r, t):
        s, q, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], dict(z[5])
        p = s // 4
        b = q // 4
        if r.n < 12 or r.error() < 0.41 or self.cool:
            return
        if h not in (1, 3) or min(pots) <= 20 or pots[1] <= 20:
            self.focus = False
            return
        left = p % 9 <= 2
        stock = [c for c in WALL if items.get(c) == 3]
        need = pots[1] - 20
        if self.touch > 16 or r.repeat >= 4 or r.clash >= 4:
            self.focus = False
            self.cool = 8
            return

        def to(c, side=0):
            for block in (b, -1) if self.lock >= 1 else (-1,):
                for pose, seq in journeys(k, s, block).get(c, ()):
                    if side and pose // 4 != side:
                        continue
                    if seq[0] < 4 and k.moves[s][seq[0]] // 4 == b and self.lock > 2:
                        return
                    return seq[0]

        if not stock and not self.focus:
            if not left:
                return
            if need < 2 or h != 3:
                return
            if t > 354:
                return
            if self.room > 9:
                return
            self.focus = True
        if stock:
            self.focus = True
        if not self.focus:
            return
        if self.lock >= 4 and b == 31:
            self.focus = False
            return
        reserve = int(g == 3 and r.loads > 0)
        if h == 3:
            limit = need - reserve - 1
            if (
                left
                and len(stock) < limit
                and self.supply < 17
                and (self.lock < 5 or b % 9 >= 5)
            ):
                c = next((v for v in WALL if v not in items), None)
                if c:
                    return to(c, c - 1)
            if left and b in (47, 48, 49) and self.lock > 1:
                return
            return to(32, 31)
        if left and len(stock) < max(1, need - reserve):
            if self.lock >= 3 and b == 10:
                return
            return to(9)
        if stock:
            c = next((v for v in reversed(WALL) if v in stock), None)
            return to(c, c + 1)
        self.focus = False


class Gap:
    """Take a plate while the other player passes the single-tile doorway."""

    def __init__(self):
        self.trouble = 0
        self.state = 0
        self.age = 0

    def resolve(self, k, z, i, r):
        s, q, h, g, pots, items = z[i], z[1 - i], z[2 + i], z[3 - i], z[4], dict(z[5])
        p, b = s // 4, q // 4
        if not self.state:
            stuck = (
                h == 1
                and g == 1
                and p % 9 >= 4
                and b in (47, 48, 49, 50)
                and min(pots) > 20
            )
            self.trouble = self.trouble + 1 if stuck else max(0, self.trouble - 2)
            if self.trouble < 14 or r.flat < 16 or r.error() < 0.40:
                return
            if len(items) > 2 or r.n > 330:
                return
            self.state = 1
            self.age = 0
            self.trouble = 0
        if self.age > 32 or p % 9 <= 3 or min(pots) <= 20:
            self.state = 0
            return
        self.age += 1
        if self.state == 1:
            if h == 1:
                return k.first[61][s]
            if h != 5:
                self.state = 0
                return
            self.state = 2
            self.age = 0
        if self.state == 2:
            if self.age < 11 and b in (47, 48, 49, 50, 46, 37, 38):
                return 4
            self.state = 3
        if self.state == 3:
            if h == 5:
                pool = (59, 58, 41, 39)
                c = next((v for v in pool if v not in items), None)
                if c is None:
                    self.state = 0
                    return
                for pose, seq in journeys(k, s, -1).get(c, ()):
                    if pose // 4 in (49, 40, 50):
                        return seq[0]
            self.state = 0
            return k.first[9][s]


class Plate:
    """Approach from above to let a plate carrier exit toward the left."""

    def __init__(self):
        self.busy = 0.0
        self.age = 0

    def move(self, k, z, i, r):
        if not r:
            return
        s, q, h, g, pots = z[i], z[1 - i], z[2 + i], z[3 - i], z[4]
        p, b = s // 4, q // 4
        self.busy = 0.93 * self.busy + (b == 52)
        if min(pots) > 20 or r.error() < 0.43 or r.n < 20 or self.busy < 4:
            self.age = 0
            return
        if h not in (1, 5):
            return
        if h == 5:
            if not self.age:
                return
            target = k.pots[1] if pots[1] <= 20 else k.pots[0]
            u = k.first[target][s]
            if u == 5 and min(pots) > 0:
                return 4
            return u
        self.age += 1
        if p == 52:
            return k.first[61][s]
        if p == 43:
            return 1
        if p == 42:
            return 2
        if p == 51:
            return 0
        if p == 50:
            return 2
        if p == 34:
            return 1
        if p == 33:
            return 1
        if p == 24:
            return 1
        if p == 25:
            return 1
        if p == 16:
            return 1
        if p == 15:
            return 1
        if p % 9 <= 2:
            return
        return k.first[61][s]


"""Briefly vacate a dispensing or delivery lane when the partner has stopped there."""


@lru_cache(256)
def walk_to(k, s, target, block):
    if s // 4 == target:
        return 4
    seen = {s // 4, block}
    q = [(s, None)]
    for pose, first in q:
        for a, nextpose in enumerate(k.moves[pose][:4]):
            cell = nextpose // 4
            if cell in seen:
                continue
            seen.add(cell)
            act = a if first is None else first
            if cell == target:
                return act
            q.append((nextpose, act))


class Free:
    """Give a cook stuck on the only service tile room to leave the station."""

    def __init__(self):
        self.blocked = 0
        self.hold = 0
        self.cool = 0

    def resolve(self, k, z, i, r):
        s, b, h, g = z[i], z[1 - i] // 4, z[2 + i], z[3 - i]
        p = s // 4
        if r.n < 15 or r.error() < 0.4:
            return
        # A resting cook can cover the far side of a stocked divider.
        # Retrieve from a reachable face even when that requires a detour.
        if h == 1 and b in (13, 22, 31) and min(z[4]) > 20 and r.idle >= 7 and z[5]:
            stock = [c for c, v in z[5] if v == 3 and c in WALL]
            if stock and max(stock) + 1 <= b:
                accessible = journeys(k, s, b)
                choices = [
                    (len(path), c, path[0])
                    for c in stock
                    for pose, path in accessible.get(c, ())
                ]
                if choices:
                    return min(choices)[2]
        if (
            h == 1
            and g == 1
            and min(z[4]) > 20
            and r.flat >= 20
            and p in (13, 22, 31)
            and b in (22, 31, 40)
        ):
            if p == 13:
                return 1 if b != 22 or s % 4 == 2 else 2
            if p == 22:
                if b == 40:
                    return 3
                return 3 if s % 4 != 3 and b == 31 and z[1 - i] % 4 == 2 else 1
            if p == 31 and b == 40:
                return 1
        self.cool = max(0, self.cool - 1)
        stuck = (h == 9 and b == 16) or (h == 1 and b == 52 and min(z[4]) <= 20)
        if not stuck:
            self.blocked = self.hold = 0
            return
        self.blocked += 1
        if self.blocked < 18 or self.cool:
            return
        if g == 5 and b == 52 and self.blocked < 32:
            return
        if b == 52 and g == 5:
            if p == 50:
                if s % 4 != 0:
                    return 0
                self.hold += 1
                if self.hold >= 5:
                    self.blocked = 0
                    self.hold = 0
                    self.cool = 5
                return 4
            return walk_to(k, s, 50, b)
        if p == 31:
            self.hold += 1
            if self.hold >= 10:
                self.blocked = 0
                self.hold = 0
                self.cool = 8
            return 4
        return walk_to(k, s, 31, b)


def decide(e, r, prob):
    t = e.room_like24
    n = t.n
    if n < 4 or r.stall >= 5 or r.repeat >= 5 or r.freeze >= 24:
        return
    a, b, d = t.cum[3:]
    best = max(a, b, d)
    if r.clan == 2 and ((prob is not None and prob[6] > 0.2) or best / n < -0.72):
        return
    if min(r.mistake) < 2 or best - max(t.cum[:3]) < 2.4:
        return
    if n < 15 and (best / n < -1.12 or r.error() > 0.52):
        return
    if n >= 15 and (best / n < -1.18 or r.error() > 0.47):
        return
    if prob is not None and n > 16 and prob[6] > 0.80:
        return
    if d > max(a, b):
        return "direct"
    return "pose"


def choose(e, obs, old, book, prob=None):
    if e.active or e.config22 is None or e.config22[0] != 9:
        return old(e, obs)
    k = e.k
    i = e.role
    z = encode(k, obs)
    if not hasattr(e, "room_r24"):
        e.room_r24 = Belief()
        e.room_plate24 = Plate()
        e.release24 = Free()
        e.room_like24 = Est()
        e.room_batch24 = Supply()
        e.room_gap24 = Gap()
        e.room_previous24 = None
        e.room_trace24 = {}
    r = e.room_r24
    side = e.room_plate24.move(k, z, i, r)
    predictor, coef = e.config22[1]["evidence"]
    evidence(r, k, r.old, z, i, predictor)
    if r.n < 90 or (r.n < 260 and r.n % 3 == 1):
        e.room_like24.obs(k, r.old, z, i, r.last, obs["step"])
    r.update(k, z, i)
    r.infer(coef)
    if z[2:] != e.room_previous24:
        e.room_previous24 = z[2:]
        e.room_trace24.clear()
    n = e.room_trace24.get(z, 0)
    e.room_trace24[z] = n + 1
    e.room_batch24.update(k, z, i)
    u = e.room_gap24.resolve(k, z, i, r)
    if side is not None:
        u = side
    clear = e.release24.resolve(k, z, i, r)
    if clear is not None:
        u = clear
    pg = (prob is not None and prob[6] > 0.55) or r.error() > 0.51
    if u is None and pg:
        u = e.room_batch24.act(k, z, i, r, obs["step"])
    label = decide(e, r, prob)
    if u is None and label is not None and n < 3:
        value = key(k, z, i, label == "pose")
        if value is not None and value < 1 << 57 and 0 < obs["remaining"] <= 94:
            u = lookup(book.get(label + "_finish"), value | (obs["remaining"] << 57))
        if u is None:
            u = lookup(book.get(label), value)
    if u is not None:
        e.response.reset_motion()
        e.exchange.clear()
        return r.sent(u)
    return r.sent(old(e, obs))
