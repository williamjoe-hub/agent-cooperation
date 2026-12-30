"""Override only connected, unseen kitchens after the self-coordination prefix ends."""

from dynamics import encode
from work13 import area
from clock25 import plan
from district25 import speed
from service_graph26 import Member, attempt
from aisle_guard26 import escape, critical, inner, opening


def prior(e, o):
    return e.prior25(o)


class Watch(Member):
    """Count correlated failures between successful deliveries."""

    def __init__(self):
        super().__init__()
        self.silent = 0
        self.intervene = False
        self.last_meal = 0
        self.backlog = 0
        self.jammed = 0
        self.emergency = 0
        self.risk = 0

    def update(self, k, z, i):
        old = self.prev
        self.learn(k, z, i)
        if old is None:
            return
        for who in (0, 1):
            if old[who + 2] == 9 and z[who + 2] == 1:
                s = old[who]
                if s // 4 + (-k.w, k.w, 1, -1)[s % 4] in k.goals:
                    self.last_meal = self.t
                    self.emergency = 0
                    self.jammed = 0
        self.silent = self.t - self.last_meal
        self.backlog = self.backlog + 1 if min(z[4]) == 0 else 0
        jam = (
            self.last_hand >= 10
            and self.peer_hand >= 10
            and (self.dry >= 15 or self.count >= 3 or self.clash >= 3)
        )
        covered = self.still >= 14 and self.peer_hand >= 17
        self.risk = self.risk + 1 if jam or covered else max(0, self.risk - 1)
        self.jammed += int(self.clash >= 1 or self.still >= 6 or self.count >= 4)
        # Separate stalled traffic from time spent waiting for a burner.
        dry = self.dry
        no_motion = self.still >= 16 and self.peer_hand >= 19
        frozen = dry >= 25 and min(self.last_hand, self.peer_hand) >= 14
        severe = dry >= 33 or dry >= 20 and self.count >= 6 or no_motion and dry >= 18
        stale = self.silent >= max(75, 2.7 * speed(k)) and (self.jammed >= 12 or self.backlog >= 34)
        if severe or frozen or stale:
            self.emergency += 1


def intervene(k, z, i, r, h, terminal):
    """Recover through one delivery before giving the normal service policy another turn."""
    # Exclusive terminal stations cannot be reached along a second route.
    # Give their queues a shorter grace period and maintain the recovery policy.
    if terminal:
        if r.risk >= 2 or r.dry >= 22 or r.backlog >= 27 and r.dry >= 10:
            r.intervene = True
        if r.t >= 62 and r.silent >= max(56, speed(k) * 2.2):
            r.intervene = True
    elif (
        r.emergency >= 2
        or r.backlog >= 25
        and r.dry >= 17
        or r.silent >= max(63, 2.45 * speed(k))
        and r.jammed >= 8
    ):
        r.intervene = True
    if not r.intervene:
        return
    if not terminal and not r.emergency and r.silent < 3:
        r.intervene = False
        r.queue.clear()
        return
    a = escape(k, z, i, r, h)
    if a is not None:
        r.queue.clear()
        return a
    return attempt(k, z, i, r, h)


def choose(e, o, old, solver=plan):
    """Retain the supplied existing policy when no special action is needed."""
    if e.surface24 is not None or not e.response.unseen or e.active or e.k.bridge:
        return old(e, o)
    k = e.k
    if len(k.onions) != 1 or len(k.plates) != 1 or len(k.goals) != 1:
        return old(e, o)
    where = area(k)
    if where <= 0:
        return old(e, o)
    if not hasattr(e, "connected26"):
        e.connected26 = Watch()
    r = e.connected26
    i = e.role
    z = encode(k, o)
    h = o["remaining"]
    r.update(k, z, i)
    a = None
    active = False
    if where == 3:
        active = critical(k)
        if (
            (active and (r.dry >= 11 or r.clash >= 2 or r.count >= 3))
            or r.available()
            and (r.dry >= 23 or r.clash >= 4 or r.count >= 5)
            and (r.dry >= 14 or r.still >= 12)
        ):
            a = inner(k, z, i, r)
            if a is not None:
                r.route.clear()
        if a is None and active and (not r.available() or min(r.fail) < 0.10 * r.t):
            a = opening(k, z, i, r, h, solver)
    if a is None and r.available():
        if where == 1:
            a = escape(k, z, i, r, h, False)
            if a is None:
                a = attempt(k, z, i, r, h)
        elif where in (2, 3):
            a = intervene(k, z, i, r, h, active)
    return r.send(e, o, prior if active else old, a)
