"""Lookup a coordinated move, canonicalizing facings which give the same movement."""

from functools import lru_cache
import numpy as np
from cross import intend
from tureen24 import state_key


def normalize(k, z, i, code, style):
    if code is None:
        return
    j = 1 - i
    b = z[j]
    if b % 4 == 0:
        return code
    args = (z[2 + j], z[2 + i], z[4], z[5], 0 if style == 3 else style)
    goal = intend(k, b, *args)
    if goal < 0 or goal > 3 or k.moves[b][goal] // 4 == z[i] // 4:
        return code
    if style == 3:
        other = [intend(k, b, *args[:-1], v) for v in (1, 2)]
    for alt in range(b // 4 * 4, b):
        if intend(k, alt, *args) == goal:
            if style == 3 and any(
                intend(k, alt, *args[:-1], v) != x for v, x in enumerate(other, 1)
            ):
                continue
            return code - ((b - alt) << 14)
    return code


@lru_cache(2)
def ledger(path):
    with np.load(path, allow_pickle=False) as w:
        ans = {k[2:]: (w[k], w["a_" + k[2:]]) for k in w.files if k.startswith("k_")}
        for x, a in ans.values():
            np.cumsum(x, dtype=np.uint64, out=x)
        return ans


def query(table, name, code):
    if code is None or name not in table:
        return
    z, v = table[name]
    j = z.searchsorted(np.uint64(code))
    if j < len(z) and int(z[j]) == code:
        return int(v[j])


class Book:
    def __init__(self, table):
        self.table = table

    def choice(self, k, z, i, t, kind):
        code = state_key(k, z, i, "cool")
        if code is None:
            return
        style = {"cool": 0, "bring": 1, "soft": 2, "joint": 3}[kind]
        code = normalize(k, z, i, code, style)
        if 274 <= t < 400 and code < 1 << 56:
            u = query(self.table, kind + "_finish", code | ((400 - t) << 56))
            if u is not None:
                return u
        return query(self.table, kind, code)
