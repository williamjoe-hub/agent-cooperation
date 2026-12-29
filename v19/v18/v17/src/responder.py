"""Inference of partner behaviour and use of simulated state-action values."""

from functools import lru_cache
import reconnect
import service8
import decision10
import dispatch12
import ring9
import serve9
import cache9
import open9
import corridor
import passage8
import mixture
from hatch import provision
from context_policy import assign, narrow_route
import numpy as np
from cross import Cross, predict
from robust import Robust, STATIC, WANDER
from dynamics import step, decode


@lru_cache(2)
def load_values(file):
    result = {}
    with np.load(file, allow_pickle=False) as data:
        for i in range(len(data.files) // 4):
            grid = tuple(map(tuple, data[f"board{i}"].tolist()))
            result[grid] = (data[f"key{i}"], data[f"a{i}"], data[f"q{i}"])
    return result


def encode_key(z, i):
    j = 1 - i
    t = z[4]
    items = z[5]
    if len(items) > 3:
        return -1
    stock = 0
    for c, h in reversed(items):
        if h == 9 or c >= 128:
            return -1
        stock = (stock << 8) + (c if h == 3 else c + 128)
    return (
        (i << 60)
        | (stock << 34)
        | (z[i] << 25)
        | (z[j] << 16)
        | ((z[2 + i] // 2) << 13)
        | ((z[2 + j] // 2) << 10)
        | (t[0] << 5)
        | (t[1] if len(t) > 1 else 23)
    )


class Responder:
    def __init__(self, option, role, k, table):
        self.k, self.i = k, role
        self.generic = Robust(k, role, option)
        self.reference = Cross(option, role)
        self.reference.k = k
        self.scores = [0.0] * 3
        self.acc = 0
        self.table = table
        self.special = False
        self.freq = 0
        self.prev = None
        self.visits = {}
        self.selections = [0, 0, 0]
        self.bridge = []
        self.mode = 2

    def reset_motion(self):
        self.prev = None
        self.bridge.clear()
        self.generic.prev = None
        self.generic.plan.clear()
        self.generic.solo.clear()
        self.reference.prev = None
        self.reference.plan.clear()

    def policy(self, z, remaining):
        return dispatch12.respond(self, z, remaining, Responder.previous_policy)

    def previous_policy(self, z, remaining):
        action = self._react(z, remaining)
        g = self.generic
        if (len(self.k.pots) == 1 and not self.unseen and z[4][0] <= 20
                and g.n >= 12 and min(self.scores) >= .13*self.acc and g.wait <= 19):
            b = g.ctrl.act(decode(self.k, z, 400 - remaining), self.i)
            if b != action:
                self.last = g.last = b
                self.bridge.clear()
                g.plan.clear()
                g.solo.clear()
                self.reference.prev = None
                self.reference.plan.clear()
            return b
        return decision10.apply(self,z,remaining,action)

    def _react(self, z, remaining):
        via = ring9.recommend(self, z, remaining)
        if via is not None:
            return via
        k, i = self.k, self.i
        j = 1 - i
        alt = self.generic
        ref = self.reference
        if getattr(self, "align", False):
            mixture.observe_alt(alt, z, Robust.observe, "align")
        else:
            alt.observe(z)
        if self.prev is not None:
            if any(self.prev[t] == 9 and z[t] == 1 for t in (2, 3)):
                self.visits.clear()
            self.acc = 0.992 * self.acc + 1
            for m in range(3):
                b = predict(k, self.prev, j, m)
                u, _ = step(k, self.prev, *((b, self.last) if i else (self.last, b)))
                self.scores[m] = 0.992 * self.scores[m] + int(
                    u[j] != z[j] or u[2 + j] != z[2 + j]
                )
            rate = min(self.scores) / self.acc
            if self.acc >= 14:
                if (
                    rate > 0.44
                    or (rate > 0.19 and rate > alt.error - 0.018)
                    or (rate > 0.115 and rate > alt.error + 0.050)
                ):
                    self.special = True
                if (
                    self.acc >= 25
                    and rate < 0.40
                    and (
                        (rate < 0.13 and rate < alt.error + 0.04)
                        or rate + 0.055 < alt.error
                    )
                ):
                    self.special = False
        self.prev = z
        self.visits[z] = self.visits.get(z, 0) + 1
        if self.service_model is not None or self.unseen:
            action = (service8.propose(self, z, remaining) if self.service_model is not None
                      else open9.adapt(self, z, remaining))
            if action is not None:
                self.bridge.clear()
                ref.prev = None
                ref.plan.clear()
                alt.plan.clear()
                alt.solo.clear()
                self.last = alt.last = action
                return action
        assign(self, z)
        proposal = provision(self, z)
        if proposal is None and self.special and not k.bridge:
            if getattr(self, "align", False):
                proposal = mixture.propose(self, z, remaining, "align")
            if proposal is None and self.unseen:
                proposal = passage8.propose(self, z, remaining)
            if proposal is None:
                proposal = narrow_route(self, z, remaining)
        if self.special:
            ref.prev = None
            ref.plan.clear()
            # For a moving but highly unpredictable partner, do not
            # commit to a long plan whose transitions keep failing.
            if proposal is not None:
                a = proposal
                alt.plan.clear()
                alt.solo.clear()
                alt.last = a
            elif alt.error > 0.315 and alt.mode not in (STATIC, WANDER):
                a = alt.ctrl.act(decode(k, z, 400 - remaining), i)
                alt.plan.clear()
                alt.last = a
            else:
                a = alt.choose(z, remaining)
            self.selections[2] += 1
        else:
            a = None
            if (
                self.table is not None
                and self.mode
                and remaining > 40
                and self.visits[z] <= 4
            ):
                keys, act, q = self.table
                code = encode_key(z, i)
                p = keys.searchsorted(np.uint64(code)) if code >= 0 else len(keys)
                if p < len(keys) and int(keys[p]) == code:
                    a = int(act[p])
                elif self.mode >= 2:
                    if self.bridge and self.bridge[-1][0] != z:
                        self.bridge.clear()
                    if not self.bridge and not ref.plan:
                        self.bridge = list(
                            reversed(
                                reconnect.search(
                                    self.table,
                                    k,
                                    z,
                                    i,
                                    ref.style,
                                    encode_key,
                                    limit=220,
                                )
                            )
                        )
                    if self.bridge:
                        _, a = self.bridge.pop()
            ref.style = min(range(3), key=self.scores.__getitem__)
            if a is not None:
                self.selections[1] += 1
                ref.prev = None
                ref.plan.clear()
            else:
                self.selections[0] += 1
                a = ref.policy(z, remaining)
            alt.plan.clear()
            alt.solo.clear()
            alt.last = a
        if self.unseen:
            adjusted = corridor.guard(self, z, a)
            if adjusted != a:
                a = adjusted
                alt.last = a
        a = alt.last = serve9.limited(self, z, remaining, a)
        a = alt.last = cache9.choose(self, z, remaining, a, True)
        self.last = a
        return a
