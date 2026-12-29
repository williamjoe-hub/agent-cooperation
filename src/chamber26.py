"""Allocate work independently in each public multiroom episode."""

from pathlib import Path
from dynamics import encode
from compass26 import Compass, TICKS, get, proba
from traffic26 import Forecast
from pan26 import Pan, read_pan
from oven26 import extra
from ledger26 import Book, ledger
from sprout25 import load

WEIGHTS = Path(__file__).parent


class Room:
    def __init__(self, e, z):
        self.cook = Forecast(e.k, z, e.role)
        self.log = Compass()
        self.pan = None
        self.last = 4
        self.kind = None
        self.closed = False

    def predict(self, e, z, t):
        """Score plausible work habits, including those in which roles are exchanged."""
        x = self.log.features(z, e.role, t)
        x.extend(extra(e.track24, e.sense24))
        x.extend(self.pan.summary())
        return proba(get(WEIGHTS / "copper26.npz"), x)

    def choose(self, e, z, t):
        w = self.log.log
        bad = min(w.bad)
        fit = e.track24.fit.cum
        gap = max(fit[:3]) - max(fit[3:])
        if t >= 30 and bad <= 0.10 * t and max(w.ll) > -0.47 * t - 0.6 and gap >= -2.0:
            return "deli"
        if t < 16 or bad < 3:
            return
        joint, slow, raw, imit, rule = self.predict(e, z, t)
        precise = fit[5] > max(fit[3:5]) + 0.85 and fit[5] > -0.72 * e.track24.fit.n
        if precise and imit > 0.23 and joint < 0.72 and slow < 0.62:
            return
        if t >= 24 and bad >= 4 and bad > 0.12 * t + 0.25:
            if (
                joint > 0.42
                and joint > 2.5 * (imit + rule)
                and (w.fetched or w.fed or joint > 0.70)
                and (self.pan.m[0] > self.pan.m[1] or joint > 0.84)
            ):
                return "abacus"
        early = (
            slow > 0.83
            and joint < 0.09
            and max(w.ll) < -0.65 * t
            and max(fit[3:]) < -0.85 * e.track24.fit.n
        )
        if (
            (t >= 30 or early)
            and bad > 0.12 * t + 0.25
            and slow > 0.76
            and raw < 0.18
            and imit < 0.18
        ):
            # When a partner stays put, retain the original solo routing.
            if not w.fed and max(self.log.sig.positions.values(), default=0) > 0.45 * t:
                self.closed = True
                return
            return "tonic"
        if (
            30 <= t <= 60
            and not precise
            and imit > 0.36
            and raw < 0.18
            and max(w.ll) < -0.4 * t
            and gap < -1.8
        ):
            return "basil"

    def select(self, e, name, t):
        self.kind = name
        self.since = t
        self.cook.pick = -1
        if name == "deli":
            self.book = Book(ledger(WEIGHTS / "deli26.npz"))
        else:
            self.strategy = load(WEIGHTS / (name + "26.npz"))
            self.pan = None
        e.debug25 = dict(kind=name, t=t)

    def cooperate(self, e, z, t):
        """Use joint routes first when the teammate follows predictable paths."""
        w = self.log.log
        k = e.k
        i = e.role
        s, b, m = w.ll
        if b > max(s, m) + 1.25:
            a = self.book.choice(k, z, i, t, "bring")
            if a is not None:
                self.cook.pick = -1
                return a
        a = self.book.choice(k, z, i, t, "joint")
        if a is not None:
            self.cook.pick = -1
            return a
        return self.cook.pick_task(z, t, load(WEIGHTS / "basil26.npz"))

    def play(self, e, o, prior):
        if self.closed:
            return prior(e, o)
        t = o["step"]
        i = e.role
        z = encode(e.k, o)
        a = self.cook
        if t:
            a.note(z, self.last, t)
        if self.kind in (None, "deli"):
            before = self.log.log.old
            self.log.observe(e.k, z, i, self.last, t)
            if self.pan is None:
                self.pan = Pan(read_pan(WEIGHTS / "pan26.npz"))
            elif t <= 76:
                self.pan.add(e.k, before, z, i, self.last)
            if self.kind is None:
                if not e.active and t in TICKS and 16 <= t <= 76:
                    name = self.choose(e, z, t)
                    if name is not None:
                        self.select(e, name, t)
                if t >= 76 and self.kind is None:
                    self.closed = True
            elif t <= 76:
                if t in TICKS and min(self.log.log.bad) > 0.13 * t + 1:
                    p = self.predict(e, z, t)
                    self.select(
                        e, "abacus" if p[0] > 0.56 else "tonic" if p[1] > 0.58 else "basil", t
                    )
        if self.kind is None:
            u = prior(e, o)
        elif self.kind == "deli":
            u = self.cooperate(e, z, t)
            if t < 76:
                s = e.sense24
                e.track24.watch(e.k, z, i, s)
                s.update(e.k, z, i)
                s.sent(u)
        else:
            # A sustained absence of pot or delivery events can invalidate the initial role split.
            if (
                self.kind in ("abacus", "basil")
                and 70 <= t < 305
                and t > self.since + 10
                and a.empty >= 58
            ):
                self.select(e, "tonic", t)
            u = a.pick_task(z, t, self.strategy)
        self.last = int(u)
        return self.last


def control(e, o, prior):
    if not hasattr(e, "room26"):
        e.room26 = Room(e, encode(e.k, o))
    return e.room26.play(e, o, prior)
