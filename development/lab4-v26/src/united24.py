"""Outer routing wrapper for unfamiliar partners."""

import freight24
import station24


class History:
    def __init__(self):
        self.c = freight24.History()
        self.s = station24.History()
        self.a = 4


def attempt(k, z, i, r, h):
    r.c.a = r.a
    r.s.a = r.a
    x = freight24.attempt(k, z, i, r.c, h)
    if x is None:
        return station24.attempt(k, z, i, r.s, h)
    return x


def choose(e, obs, old):
    return freight24.choose(e, obs, lambda e, o: station24.choose(e, o, old))
