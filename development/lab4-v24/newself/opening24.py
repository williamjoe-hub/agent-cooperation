"""Defer comparison of opening plans only when the first moves are forced."""
from functools import lru_cache
from core import kitchen
from dynamics import encode, decode
from pair22 import Team as Prior
from swarmteam import dynamic, utility
from transfer8 import eligible, realized, proposal
from team import _choices
from exact import bonus


@lru_cache(maxsize=128)
def forced(k, z, opt):
    if not eligible(k) or z[2:] != (1, 1, (23, 23), ()):
        return None
    moves = _choices(k, z)
    if len(moves) != 1:
        return None
    path = moves[0][2]
    if len(path) < 2:
        return None
    other = dynamic(k, z, opt)
    if not other:
        return None
    lower = utility(k, z, other)[0]
    if lower <= 0:
        return None
    # Every ordinary beam path and every event-table path must start with
    # this unique edge. A different entry can be ruled out only when the
    # table both beats its order count and wins the fallback comparison.
    if other[:2] != path[:2]:
        extra = bonus(k, z, opt)
        if not extra:
            return None
        orders = utility(k, z, extra)[0]
        if orders <= lower:
            return None
        if orders <= realized(k, z, other, 400, opt):
            if realized(k, z, extra, 400, opt) <= realized(k, z, other, 400, opt):
                return None
        lower = orders
    return path[:2], lower


@lru_cache(maxsize=128)
def shared(k, z, pair, lower, opt):
    q = proposal(k, z, 399, True)
    return not q or q[0] == pair or realized(k, z, q, 399, opt) <= lower


class Team(Prior):
    def pair(self, obs):
        t = obs['step']
        if t == 0 and self.k is None:
            k = kitchen(obs)
            z = encode(k, obs)
            pending = forced(k, z, self.option)
            if pending is not None:
                pair, lower = pending
                self.pending = (k, z, pair[1], lower, None)
                return list(pair[0])
        elif t <= 2 and self.k is None and getattr(self, 'pending', None):
            k, first, pair, lower, second = self.pending
            if t == 1:
                now = encode(k, obs)
                if shared(k, now, pair, lower, self.option):
                    self.pending = (k, first, pair, lower, now)
                    return list(pair)
            self.pending = None
            super().pair(decode(k, first, 0))
            if second is not None:
                super().pair(decode(k, second, 1))
        return super().pair(obs)

