"""Directed counter scheduling for a connected two-pot kitchen.

A layout chooses a few complementary storage sites rather than two copies of
one shortcut. For a one-way transfer, keep each end on its cheapest approach
from the supply or destination. This limits the number of repeated visits.
"""
from functools import lru_cache
import numpy as np
from packed25 import Factory


def access(k, entries, slack=0):
    rules = {}
    for c, material in entries:
        faces = [s for s, d in k.dist[c].items() if d == 1]
        put = {}
        get = {}
        for h in (1, 2, 3):
            if not material & (17 << h):
                continue
            src = (None, k.onions, k.plates, k.pots)[h]
            dst = (None, k.pots, k.pots, k.goals)[h]
            for targets, record in ((src, put), (dst, get)):
                for u in targets:
                    v = k.dist[u]
                    bound = min(v[y] for y in faces) + slack
                    for s in faces:
                        if v[s] <= bound:
                            record[s] = record.get(s, 0) | (1 << h)
        for s in faces:
            rules[s] = put.get(s, 0), get.get(s, 0)
    return rules


class Flow(Factory):
    def __init__(self, k, entries, food=2, dishes=2, early=23, slots=2, slack=0, cap=430000):
        super().__init__(k, dict(entries), food=food, dishes=dishes, early=early, maxslots=slots, cap=cap)
        self.put = self.get = ()
        if slack >= 0:
            rules = access(k, entries, slack)
            self.put, self.get = [15] * self.n, [15] * self.n
            for s, (a, b) in rules.items():
                self.put[self.ix[s]] = a
                self.get[self.ix[s]] = b

    def tasks(self, material):
        level, jobs = super().tasks(material)
        if not self.put:
            return level, jobs
        prev = material >> 18
        allowed = []
        for job in jobs:
            site = job[0] % self.n
            offset = self.site[site] - 5
            if offset >= 0:
                stock = job[2] >> 18
                item = ((prev ^ stock) >> (2 * offset)) & 3
                active = self.put if stock > prev else self.get
                if not (active[site] >> item & 1):
                    continue
            allowed.append(job)
        self.jobs[material] = level, allowed
        return level, allowed

